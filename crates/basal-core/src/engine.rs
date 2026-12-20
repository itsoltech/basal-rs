//! Request pipeline independent of the GPU backend: items -> prompts and token ids of both option orders -> packed
//! rows -> backend letter logits -> averaged, calibrated distributions -> System One answers.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};

use crate::decision::{self, answer, calibrate, canonical_average, softmax};
use crate::execution::{BackgroundSupport, ExecutionError, StopToken, WorkClass};
use crate::manifest::{ModelManifest, TwoWay};
use crate::pack::{chunks, chunks_with_budget, pack_slices, two_way_rows, Packed, TrieSize};
use crate::planner::{
    BackendCaps, HostStaging, PlanBudget, PlanCaps, PlanContext, PlanError, PlanOptions, PlanStage, PlannerLoadError,
    RequestPlanner, TOKENIZER_BYTES_PER_BYTE,
};
use crate::prompt::{render_model_with_layout, ChatStyle, OptionOrders, PromptFormat, PromptLayout};
use crate::request::{DecideError, Item};
use crate::reread;
use crate::tokenize::BasalTokenizer;

/// A forward implementation: packed rows in, letter logits (float32, before softmax) of every readout out.
pub trait Backend {
    /// Precision, device and kernel choices, recorded in reports.
    fn describe(&self) -> Value;
    /// `rows[r]` is one packed row, `letters[r][k]` the letter token ids of its readout `rows[r].last[k]`.
    /// Returns `[row][readout][letter]`.
    fn letter_logits(&mut self, rows: &[&Packed], letters: &[&[Vec<u32>]]) -> Result<Vec<Vec<Vec<f32>>>>;
    /// Causal generation readout at the last token. Within a session, `prefix` must strictly extend the previous
    /// exact token prefix. The first call prefills; implementations may retain request-local K/V until
    /// [`Backend::end_generation`]. Forks must start without a session. Default: recompute the full prefix.
    fn generation_logits(&mut self, prefix: &[u32], codes: &[u32]) -> Result<Vec<f32>> {
        ensure!(!prefix.is_empty() && !codes.is_empty(), "empty generation prefix/readout");
        let row = pack_slices(&[prefix]);
        let codes = [codes.to_vec()];
        let mut out = self.letter_logits(&[&row], &[&codes])?;
        ensure!(out.len() == 1 && out[0].len() == 1, "generation readout shape mismatch");
        Ok(out.remove(0).remove(0))
    }
    /// Clear request-local generation state, including after failure/stop and before any independent P2 readout.
    /// Idempotent; default: no retained state.
    fn end_generation(&mut self) -> Result<()> {
        Ok(())
    }
    /// Transient bound during generation, including the retained old and replacement request K/V through the
    /// full configured context represented by `shape`. Default: the stateless full-prefix bound.
    fn generation_work_bound(&self, shape: &crate::planner::DeviceWorkShape) -> crate::planner::DeviceWorkBound {
        self.device_work_bound(shape)
    }
    /// Host staging during generation, including retained request K/V metadata. Default: stateless forward staging.
    fn generation_host_staging(&self) -> Option<HostStaging> {
        self.host_staging()
    }
    /// Enabled trained-head capability only; plain backends expose none.
    fn early_exit_caps(&self) -> Option<&crate::early_exit::ExitCaps> {
        None
    }
    /// Explicit immutable request policy. Unsupported backends refuse even off rather than ignore it.
    fn letter_logits_with_policy(
        &mut self,
        _rows: &[&Packed],
        _letters: &[&[Vec<u32>]],
        _policy: &str,
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        bail!("this backend has no trained early-exit implementation")
    }
    /// Precompute a token prefix that rows may start with (positions 0..len). Exact: a row uses it only when its
    /// token ids begin with exactly these ids. Default: not supported, ignored.
    fn add_prefix(&mut self, _ids: &[u32]) -> Result<()> {
        Ok(())
    }
    /// The model has an evidence head (basal-1.5 `evidence_head.pt`).
    fn has_evidence(&self) -> bool {
        false
    }
    /// Evidence head on the plain causal forward of `ids`: start / end log-probabilities over the tokens `t0..t1`,
    /// queried by the final state of the last token.
    fn evidence_scores(&mut self, _ids: &[u32], _t0: usize, _t1: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        anyhow::bail!("this backend has no evidence head")
    }
    /// A second backend on the same device sharing the weights and precomputed template prefixes (its own state
    /// cache), for a second engine thread. Default: not supported.
    fn fork(&self) -> Result<Self>
    where
        Self: Sized,
    {
        anyhow::bail!("this backend cannot be forked")
    }
    /// Share the device with another engine through `gate` (urgent lane, or preemptible between layers).
    /// Default: ignored.
    fn set_gate(&mut self, _gate: std::sync::Arc<crate::gate::Gate>, _urgent: bool) {}
    /// Share device `device` (an ordinal this backend runs on) with other engines through `gate`. A backend placed on
    /// several devices takes one gate per device and holds at most one of them at a time. Default: [`Backend::set_gate`]
    /// (a backend on one device).
    fn set_device_gate(&mut self, device: usize, gate: std::sync::Arc<crate::gate::Gate>, urgent: bool) -> Result<()> {
        let _ = device;
        self.set_gate(gate, urgent);
        Ok(())
    }
    /// Readiness of this backend's device, shared with its forks. Default: not reported.
    fn device_health(&self) -> Option<DeviceHealth> {
        None
    }
    fn media_kinds(&self) -> Vec<crate::media::Kind> {
        Vec::new()
    }
    /// Decode/prepare on the model worker, outside the Tokio executor; no GPU state mutation.
    fn prepare_media(&self, _entries: &Value, _detail: &str) -> Result<Arc<crate::media::ProcessedMedia>> {
        bail!("this backend does not take media")
    }
    /// Request-scoped encoder outputs, retained only until end_media. Forks must own independent slots.
    fn begin_media(&mut self, _media: &crate::media::ProcessedMedia) -> Result<()> {
        bail!("this backend does not take media")
    }
    fn media_logits(&mut self, _prompts: &[&[u32]], _codes: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        bail!("this backend does not take media")
    }
    /// System One assets in prompt occurrence order; indices address the session's encoded images.
    /// An empty mapping is a text-only question in a request that also contains images.
    fn asset_logits(&mut self, _prompts: &[&[u32]], _codes: &[&[u32]], _order: &[&[usize]]) -> Result<Vec<Vec<f32>>> {
        bail!("this backend does not support positioned image assets")
    }
    fn end_media(&mut self) {}
    /// Share device `device` with other engines through `gate` in work class `class`. Default: the online classes
    /// through [`Backend::set_device_gate`]; [`WorkClass::Background`] is refused, because a backend without
    /// cooperative stop checks and drained releases cannot honour background controls.
    fn set_device_work_class(
        &mut self,
        device: usize,
        gate: Arc<crate::gate::Gate>,
        class: WorkClass,
    ) -> std::result::Result<(), ExecutionError> {
        match class {
            WorkClass::Background => Err(ExecutionError::Unsupported {
                reason: "this backend has no cooperative background execution".into(),
            }),
            online => self
                .set_device_gate(device, gate, online == WorkClass::OnlineMain)
                .map_err(|e| ExecutionError::Gate(e.into())),
        }
    }
    /// Whether this backend can run [`WorkClass::Background`] work with forwards of up to `max_forward_tokens`
    /// tokens. Default: unsupported.
    fn background_support(&self, max_forward_tokens: usize) -> BackgroundSupport {
        let _ = max_forward_tokens;
        BackgroundSupport::Unsupported("this backend has no cooperative background execution".into())
    }
    /// Stop token observed at gate entry, resume and every checkpoint of background work (`None` clears it).
    /// Default: refuses a token, since checkpoints of this backend would not observe it.
    fn set_stop_token(&mut self, stop: Option<StopToken>) -> std::result::Result<(), ExecutionError> {
        match stop {
            None => Ok(()),
            Some(_) => Err(ExecutionError::Unsupported { reason: "this backend does not observe stop tokens".into() }),
        }
    }
    /// Prepare this backend (a fork) for [`WorkClass::Background`] before its gate is set: no private state
    /// survives a call except resident weights and pinned prefixes shared with the online engine (a state cache is
    /// disabled and emptied). Default: refused, so a backend that keeps unknown private state is not used for
    /// background work.
    fn configure_background(&mut self) -> std::result::Result<(), ExecutionError> {
        Err(ExecutionError::Unsupported { reason: "this backend cannot be configured for background work".into() })
    }
    /// Health of this backend's own GPU work, also where [`Backend::device_health`] reports none: marked lost when
    /// the end of its GPU work could not be confirmed. Background work requires it. Default: `device_health`.
    fn work_health(&self) -> Option<DeviceHealth> {
        self.device_health()
    }
    /// Release device memory of finished or failed calls that the backend frees lazily, without waiting for the
    /// device. Default: nothing to do (allocations are released when a call returns).
    fn release_work(&mut self) -> std::result::Result<(), ExecutionError> {
        Ok(())
    }
    /// The media processor shared with forks, for offline planning without the backend ([`PlanCaps`]). Default: none.
    fn media_processor(&self) -> Option<Arc<crate::media::Processor>> {
        None
    }
    /// Host staging of this backend's calls as linear coefficients, for execution host bounds ([`exec_bound`]).
    /// Default: unknown (background admission then stays disabled for this backend).
    ///
    /// [`exec_bound`]: crate::planner::exec_bound
    fn host_staging(&self) -> Option<HostStaging> {
        None
    }
    /// Conservative transient device memory of running work of `shape` (one `Engine::run_plans` micro-batch),
    /// per device, excluding resident weights, pinned prefixes, GEMM workspaces, allocator retention and the online
    /// reserve ([`crate::planner::DeviceWorkEstimate`]). Default: unknown, so background stays disabled for a
    /// backend without a source-derived bound.
    fn device_work_bound(&self, shape: &crate::planner::DeviceWorkShape) -> crate::planner::DeviceWorkBound {
        let _ = shape;
        crate::planner::DeviceWorkBound::Unknown("this backend has no source-derived device work bound".into())
    }
    /// Counters and occupancy of this backend's precomputed prefixes and state cache, cheap to read between calls.
    /// Default: none (the backend keeps no such cache).
    fn cache_stats(&self) -> Option<CacheStats> {
        None
    }
}

/// Precomputed K/V prefixes of a backend ([`Backend::cache_stats`]): permanent template prefixes and the bounded
/// cross-request state cache. Counters grow from the backend's creation; a fork starts its own from zero.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct CacheStats {
    /// Byte budget of the state cache (0: disabled).
    pub state_budget_bytes: u64,
    /// K/V bytes of the cached states.
    pub state_bytes: u64,
    /// Cached states.
    pub state_entries: u64,
    /// Rows that started from a cached state.
    pub state_hits: u64,
    /// Rows that found no cached state while the state cache was enabled.
    pub state_misses: u64,
    /// States added / dropped to stay within the budget (least recently used first).
    pub state_inserts: u64,
    pub state_evictions: u64,
    /// Permanent template prefixes and their K/V bytes.
    pub template_entries: u64,
    pub template_bytes: u64,
    /// Rows that started from a template prefix.
    pub template_hits: u64,
}

/// Readiness flag shared by a backend and its observers. Once marked lost, the device cannot run requests until
/// the model is loaded again; request errors, a failed allocation or a timeout do not mark it.
#[derive(Clone, Debug, Default)]
pub struct DeviceHealth(Arc<AtomicBool>);

impl DeviceHealth {
    /// Record a permanent device loss. Lock-free, so it may be called from a driver callback.
    pub fn mark_lost(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn is_lost(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct OrderJob {
    pub perm: Vec<usize>,
    pub prompt: String,
    pub input_ids: Vec<u32>,
    pub letter_ids: Vec<u32>,
    /// Present only for System One assets; one index per image occurrence in this option order.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asset_order: Option<Vec<usize>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Prepared {
    pub item: Item,
    pub orders: Vec<OrderJob>,
    /// Per-question trie for reference exports. Two-way models execute isolated rows built from `orders`
    /// once the complete request is known.
    pub packed: Packed,
    /// Tokens up to and including the state (only with `Engine::mark_state`).
    pub state_len: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct ItemResult {
    pub letter_logits: Vec<Vec<f32>>,
    pub probs: Vec<Vec<f64>>,
    pub p_avg: Vec<f64>,
    pub temperature: f64,
    pub p_cal: Vec<f64>,
}

/// How prepared questions are grouped into forwards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Batching {
    /// Upstream token-budget chunks of one-question rows (what a server does with queued questions).
    Budget,
    /// One question per forward (reference export, latency at batch 1).
    Single,
    /// All questions in shared-prefix rows (state computed once for the questions of one request); rows are cut at
    /// `Engine::tree_max_tokens` and sent in one forward per prompt language.
    Tree,
}

/// Longest packed row built by [`Batching::Tree`] (the largest upstream bucket).
/// Longest shared-prefix (tree) row. With attention per tree block the row length changes neither the cost nor the
/// result of a question, so a request with a long state keeps all its questions over one copy of the state.
pub const TREE_MAX_TOKENS: usize = 32768;
/// Most tokens of one [`Batching::Tree`] forward (sum of its rows); more rows go to further forwards.
pub const FORWARD_MAX_TOKENS: usize = 8192;

/// Validated uncertainty thresholds for adaptive option orders, on the calibrated first-order distribution.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct AutoOrderSettings {
    tau: f64,
    band: [f64; 2],
}

#[derive(Debug, thiserror::Error)]
#[error("auto tau and band must be finite and in [0, 1], with band[0] <= band[1]")]
pub struct InvalidAutoOrderSettings;

impl Default for AutoOrderSettings {
    fn default() -> Self {
        Self { tau: 0.6, band: [0.2, 0.8] }
    }
}

impl AutoOrderSettings {
    pub fn new(tau: f64, band: [f64; 2]) -> std::result::Result<Self, InvalidAutoOrderSettings> {
        if ![tau, band[0], band[1]].iter().all(|x| x.is_finite() && (0.0..=1.0).contains(x)) || band[0] > band[1] {
            return Err(InvalidAutoOrderSettings);
        }
        Ok(Self { tau, band })
    }

    pub fn tau(self) -> f64 {
        self.tau
    }

    pub fn band(self) -> [f64; 2] {
        self.band
    }

    fn uncertain(self, kind: crate::request::QType, probabilities: &[f64]) -> bool {
        if kind == crate::request::QType::Noul {
            (self.band[0]..=self.band[1]).contains(&probabilities[0])
        } else {
            probabilities.iter().copied().fold(f64::NEG_INFINITY, f64::max) < self.tau
        }
    }
}

pub struct Engine<B: Backend> {
    pub manifest: ModelManifest,
    pub tok: Arc<BasalTokenizer>,
    pub backend: B,
    /// How the questions of one request are run by `decide` (default: shared-prefix tree).
    pub request_batching: Batching,
    /// Mark the token length of the template + state in packed rows (for a backend state cache).
    pub mark_state: bool,
    /// Longest row built by [`Batching::Tree`].
    pub tree_max_tokens: usize,
    /// Most tokens of one [`Batching::Tree`] forward.
    pub forward_max_tokens: usize,
    /// Answer choice questions with 11..=255 options by the grouped strategy (`crate::large_choice`).
    pub large_choice: bool,
    /// Rounds and answer of the grouped strategy.
    pub large_choice_strategy: crate::large_choice::Strategy,
    /// Keep the joint fit after the first round of grouped large choices in [`PlanOutput::first_round`] (evaluation).
    pub trace_large_choice: bool,
    auto_orders: AutoOrderSettings,
    reread: Option<reread::Settings>,
    overflow: crate::overflow::OverflowSettings,
    thinking: Option<crate::thinking::Thinking<B>>,
    /// Stop token of background work, checked between rounds ([`Engine::set_stop_token`]); `None` online.
    stop: Option<StopToken>,
}

/// Prompt preparation without a model. No execution profile or logits are available.
pub struct NoBackend;

impl Backend for NoBackend {
    fn describe(&self) -> Value {
        json!({"backend": "none"})
    }

    fn letter_logits(&mut self, _: &[&Packed], _: &[&[Vec<u32>]]) -> Result<Vec<Vec<Vec<f32>>>> {
        bail!("this command does not load the model")
    }
}

impl Engine<NoBackend> {
    /// Keep the manifest's verified planning thresholds without claiming a GPU execution mode.
    pub fn for_planning(manifest: ModelManifest) -> Result<Self> {
        Self::from_manifest(manifest, NoBackend)
    }
}

impl<B: Backend> Engine<B> {
    pub fn new(mut manifest: ModelManifest, backend: B) -> Result<Self> {
        // A library caller can load a generic manifest before choosing a CUDA implementation.
        let execution = backend.describe();
        if let Some(point) = manifest.varloop() {
            ensure!(point.matches_execution(&execution["varloop"]), "VarLoop settings differ from the loaded backend");
        }
        if manifest.two_way.is_some()
            && (manifest.fused_u1_default || manifest.calibration_provenance.content_sha256.is_some())
        {
            manifest.bind_projection_mode(&execution)?;
        } else {
            manifest.check_weight_mode(&execution)?;
        }
        Self::from_manifest(manifest, backend)
    }

    fn from_manifest(manifest: ModelManifest, backend: B) -> Result<Self> {
        let tok = BasalTokenizer::load_for(&manifest.dir.join("tokenizer.json"), manifest.chat_style)?;
        if manifest.is_edge() {
            let crate::architecture::Architecture::Gemma4(cfg) = &manifest.config else {
                bail!("Edge requires Gemma 4");
            };
            ensure!(tok.vocab_size() <= cfg.vocab, "Edge tokenizer exceeds the GGUF vocabulary");
        }
        if manifest.chat_style != ChatStyle::Qwen35 && tok.token_id(&manifest.bos_token).is_none() {
            bail!("bos token {} is not in the vocabulary", manifest.bos_token);
        }
        Ok(Self {
            manifest,
            tok: Arc::new(tok),
            backend,
            request_batching: Batching::Tree,
            mark_state: false,
            tree_max_tokens: TREE_MAX_TOKENS,
            forward_max_tokens: FORWARD_MAX_TOKENS,
            large_choice: true,
            large_choice_strategy: crate::large_choice::Strategy::DEFAULT,
            trace_large_choice: false,
            auto_orders: AutoOrderSettings::default(),
            reread: None,
            overflow: crate::overflow::OverflowSettings::default(),
            thinking: None,
            stop: None,
        })
    }

    /// A second engine with the same options on a [`Backend::fork`] of the backend.
    pub fn fork(&self) -> Result<Self> {
        let mut e = Self::new(self.manifest.clone(), self.backend.fork()?)?;
        e.request_batching = self.request_batching;
        e.mark_state = self.mark_state;
        e.tree_max_tokens = self.tree_max_tokens;
        e.forward_max_tokens = self.forward_max_tokens;
        e.large_choice = self.large_choice;
        e.large_choice_strategy = self.large_choice_strategy;
        e.trace_large_choice = self.trace_large_choice;
        e.auto_orders = self.auto_orders;
        e.reread = self.reread;
        e.overflow = self.overflow;
        e.thinking = self.thinking.as_ref().map(crate::thinking::Thinking::fork).transpose()?;
        Ok(e)
    }

    /// Enable a separately loaded full thinking checkpoint; ordinary constructors remain off.
    pub fn set_thinking(&mut self, thinking: crate::thinking::Thinking<B>) {
        self.thinking = Some(thinking);
    }

    /// Effective thinking sources/settings for reproducible profiles, without local paths.
    pub fn thinking_profile(&self) -> Value {
        self.thinking.as_ref().map_or_else(
            || json!({"mode":"off"}),
            |t| {
                json!({
                    "mode":"auto", "limits":t.caps.settings, "sources":t.sources,
                    "calibration":{"content_sha256":t.manifest.calibration_provenance.content_sha256,
                        "status":t.calibration_label}, "vocab":t.caps.vocab,
                })
            },
        )
    }

    /// Apply gate ownership to both independently cached models.
    pub fn set_device_gate(&mut self, device: usize, gate: Arc<crate::gate::Gate>, urgent: bool) -> Result<()> {
        self.backend.set_device_gate(device, gate.clone(), urgent)?;
        if let Some(t) = &mut self.thinking {
            t.backend.set_device_gate(device, gate, urgent)?;
        }
        Ok(())
    }

    pub fn set_device_work_class(
        &mut self,
        device: usize,
        gate: Arc<crate::gate::Gate>,
        class: WorkClass,
    ) -> std::result::Result<(), ExecutionError> {
        if class == WorkClass::Background && self.reread.is_some() {
            return Err(ExecutionError::Unsupported { reason: reread::UNBOUNDED.into() });
        }
        self.backend.set_device_work_class(device, gate.clone(), class)?;
        if let Some(t) = &mut self.thinking {
            t.backend.set_device_work_class(device, gate, class)?;
        }
        Ok(())
    }

    /// Every backend's work health must be observed when deciding whether a replica is usable.
    pub fn work_health(&self) -> Vec<DeviceHealth> {
        self.backend
            .work_health()
            .into_iter()
            .chain(self.thinking.as_ref().and_then(|t| t.backend.work_health()))
            .collect()
    }

    pub fn set_auto_orders(&mut self, settings: AutoOrderSettings) {
        self.auto_orders = settings;
    }

    pub fn auto_orders(&self) -> AutoOrderSettings {
        self.auto_orders
    }

    /// Configure conditional second reads before planning requests. None restores single-pass decisions.
    pub fn set_reread(
        &mut self,
        settings: Option<reread::Settings>,
    ) -> std::result::Result<(), reread::InvalidSettings> {
        if let Some(settings) = settings {
            if self.stop.is_some() {
                return Err(reread::InvalidSettings::Background);
            }
            settings.validate(self)?;
        }
        self.reread = settings;
        Ok(())
    }

    /// Upstream model metadata and decision-rule signature, or JSON null when disabled.
    pub fn reread_profile(&self) -> Value {
        json!(self.reread)
    }

    pub fn set_context_overflow(&mut self, settings: crate::overflow::OverflowSettings) {
        self.overflow = settings;
    }

    pub fn context_overflow(&self) -> crate::overflow::OverflowSettings {
        self.overflow
    }

    /// Precompute the prompt template up to the state for both languages: the longest common token prefix of two
    /// prompts that differ in the state (and question for noncanonical layouts). Rows reuse it only on an exact
    /// token match; varying both prevents the qfirst probe question from entering the static prefix.
    pub fn warm_static_prefixes(&mut self) -> Result<Vec<usize>> {
        if self.manifest.two_way.is_some() {
            return Ok(Vec::new());
        }
        let mut lens = Vec::new();
        for lang in [crate::prompt::Lang::Pl, crate::prompt::Lang::En] {
            let a = self.tok.encode(&render_model_with_layout(
                self.manifest.chat_style,
                self.manifest.prompt_format,
                self.manifest.layout,
                &self.manifest.bos_token,
                "a",
                "q",
                &["x", "y"],
                lang,
            )?)?;
            let b = self.tok.encode(&render_model_with_layout(
                self.manifest.chat_style,
                self.manifest.prompt_format,
                self.manifest.layout,
                &self.manifest.bos_token,
                "b",
                if self.manifest.layout == PromptLayout::Canonical { "q" } else { "r" },
                &["x", "y"],
                lang,
            )?)?;
            let n = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
            self.backend.add_prefix(&a[..n])?;
            lens.push(n);
        }
        Ok(lens)
    }

    /// Run independent items with the backend default. Active exits group each item with all its option orders.
    pub fn run(&mut self, prepared: &[Prepared], batching: Batching) -> Result<Vec<ItemResult>> {
        let policy = self.backend.early_exit_caps().map(|c| c.default_policy().to_owned());
        if let Some(policy) = policy.as_deref().filter(|p| *p != "off") {
            let mut results = Vec::with_capacity(prepared.len());
            for item in prepared {
                results.extend(self.run_exit(std::slice::from_ref(item), policy)?);
            }
            return Ok(results);
        }
        self.run_with_policy(prepared, batching, policy.as_deref(), |i| i)
    }

    fn run_with_policy(
        &mut self,
        prepared: &[Prepared],
        batching: Batching,
        policy: Option<&str>,
        request_of: impl Fn(usize) -> usize,
    ) -> Result<Vec<ItemResult>> {
        if let Some(policy) = policy {
            self.backend
                .early_exit_caps()
                .context("explicit early_exit requires an enabled trained-head backend")?
                .thresholds(policy)?;
        }
        if let Some(policy) = policy.filter(|p| *p != "off") {
            return self.run_exit(prepared, policy);
        }
        if let Some(limits) = self.manifest.two_way {
            return self.run_two_way(prepared, batching, request_of, limits);
        }
        // forwards -> rows -> (questions of the row, packed row)
        let calls: Vec<Vec<(Vec<usize>, Packed)>> = match batching {
            // Chunks never mix prompt languages: rows of one forward then start with the same template prefix,
            // which the backend can precompute.
            Batching::Budget => [crate::prompt::Lang::Pl, crate::prompt::Lang::En]
                .into_iter()
                .flat_map(|lang| {
                    let idx: Vec<usize> = (0..prepared.len()).filter(|&i| prepared[i].item.lang == lang).collect();
                    chunks(&idx.iter().map(|&i| prepared[i].packed.ids.len()).collect::<Vec<_>>())
                        .into_iter()
                        .map(|c| c.into_iter().map(|j| (vec![idx[j]], prepared[idx[j]].packed.clone())).collect())
                        .collect::<Vec<_>>()
                })
                .collect(),
            Batching::Single => (0..prepared.len()).map(|i| vec![(vec![i], prepared[i].packed.clone())]).collect(),
            Batching::Tree => [crate::prompt::Lang::Pl, crate::prompt::Lang::En]
                .into_iter()
                .filter_map(|lang| {
                    // questions about one state next to each other (first appearance order), so that a row shares
                    // the state across requests
                    let mut idx: Vec<usize> = (0..prepared.len()).filter(|&i| prepared[i].item.lang == lang).collect();
                    let mut first: HashMap<&str, usize> = HashMap::new();
                    for (k, &i) in idx.iter().enumerate() {
                        first.entry(prepared[i].item.state.as_str()).or_insert(k);
                    }
                    idx.sort_by_key(|&i| first[prepared[i].item.state.as_str()]);
                    (!idx.is_empty()).then(|| {
                        let rows = tree_rows(prepared, &idx, self.tree_max_tokens);
                        // consecutive rows up to `forward_max_tokens` per forward
                        let mut calls: Vec<Vec<(Vec<usize>, Packed)>> = vec![];
                        let mut used = 0;
                        for row in rows {
                            let n = row.1.ids.len();
                            if calls.is_empty() || used + n > self.forward_max_tokens {
                                calls.push(vec![]);
                                used = 0;
                            }
                            used += n;
                            calls.last_mut().unwrap().push(row);
                        }
                        calls
                    })
                })
                .flatten()
                .collect(),
        };
        let mut out: Vec<Option<ItemResult>> = vec![None; prepared.len()];
        for rows in calls {
            let letters: Vec<Vec<Vec<u32>>> = rows
                .iter()
                .map(|(idx, _)| {
                    idx.iter().flat_map(|&i| prepared[i].orders.iter().map(|o| o.letter_ids.clone())).collect()
                })
                .collect();
            let lrefs: Vec<&[Vec<u32>]> = letters.iter().map(Vec::as_slice).collect();
            let prefs: Vec<&Packed> = rows.iter().map(|(_, p)| p).collect();
            let logits = self.backend.letter_logits(&prefs, &lrefs)?;
            for ((idx, _), row) in rows.iter().zip(logits) {
                let mut it = row.into_iter();
                for &i in idx {
                    let lg: Vec<Vec<f32>> = it.by_ref().take(prepared[i].orders.len()).collect();
                    out[i] = Some(self.finish(&prepared[i], lg));
                }
            }
        }
        Ok(out.into_iter().map(Option::unwrap).collect())
    }

    /// Each request occupies a contiguous range in this round. Compute the record cap before sorting,
    /// then send one row per order even for over-limit prompts and restore the original readout order.
    fn run_two_way(
        &mut self,
        prepared: &[Prepared],
        batching: Batching,
        request_of: impl Fn(usize) -> usize,
        limits: TwoWay,
    ) -> Result<Vec<ItemResult>> {
        let mut jobs = Vec::new();
        let mut start = 0;
        while start < prepared.len() {
            let request = request_of(start);
            let mut end = start + 1;
            while end < prepared.len() && request_of(end) == request {
                end += 1;
            }
            let group = &prepared[start..end];
            ensure!(group.iter().all(|p| !p.orders.is_empty()), "empty decision orders");
            let orders = group.iter().flat_map(|p| &p.orders);
            let prompts: Vec<_> = orders.clone().map(|o| o.input_ids.as_slice()).collect();
            jobs.extend(orders.zip(two_way_rows(&prompts, &limits)));
            start = end;
        }
        let lens: Vec<_> = jobs.iter().map(|(order, _)| order.input_ids.len()).collect();
        let calls = match batching {
            Batching::Single => (0..jobs.len()).map(|i| vec![i]).collect(),
            Batching::Budget => chunks(&lens),
            Batching::Tree => chunks_with_budget(&lens, self.forward_max_tokens),
        };
        let mut logits = vec![None; jobs.len()];
        for call in calls {
            self.check_stop()?;
            let rows =
                call.iter().map(|&i| Packed::isolated(&jobs[i].0.input_ids, jobs[i].1)).collect::<Result<Vec<_>>>()?;
            let refs: Vec<_> = rows.iter().collect();
            let letters: Vec<_> = call.iter().map(|&i| std::slice::from_ref(&jobs[i].0.letter_ids)).collect();
            let results = self.backend.letter_logits(&refs, &letters)?;
            ensure!(results.len() == call.len(), "two-way row count mismatch");
            for (i, row) in call.into_iter().zip(results) {
                let [values]: [_; 1] = row.try_into().map_err(|_| anyhow::anyhow!("expected one readout per row"))?;
                ensure!(values.len() == jobs[i].0.letter_ids.len(), "two-way code count mismatch");
                logits[i] = Some(values);
            }
        }
        let mut logits = logits.into_iter();
        prepared
            .iter()
            .map(|p| {
                let values = logits.by_ref().take(p.orders.len()).collect::<Option<_>>().context("missing readout")?;
                Ok(self.finish(p, values))
            })
            .collect()
    }

    fn run_exit(&mut self, prepared: &[Prepared], policy: &str) -> Result<Vec<ItemResult>> {
        ensure!(self.manifest.two_way.is_none(), "trained early exits require a causal model");
        let units = crate::early_exit::units(prepared)?;
        let mut logits: Vec<Vec<Option<Vec<f32>>>> = prepared.iter().map(|p| vec![None; p.orders.len()]).collect();
        for chunk in crate::early_exit::chunks(&units) {
            self.check_stop()?;
            let rows: Vec<_> = chunk.iter().map(|&i| &units[i].packed).collect();
            let letters: Vec<Vec<_>> = chunk
                .iter()
                .map(|&i| units[i].owners.iter().map(|&(p, o)| prepared[p].orders[o].letter_ids.clone()).collect())
                .collect();
            let refs: Vec<_> = letters.iter().map(Vec::as_slice).collect();
            let results = self.backend.letter_logits_with_policy(&rows, &refs, policy)?;
            ensure!(results.len() == chunk.len(), "early-exit row mapping mismatch");
            for (&i, row) in chunk.iter().zip(results) {
                ensure!(row.len() == units[i].owners.len(), "early-exit readout mapping mismatch");
                for (&(p, o), values) in units[i].owners.iter().zip(row) {
                    ensure!(values.len() == prepared[p].orders[o].letter_ids.len(), "early-exit code mapping mismatch");
                    logits[p][o] = Some(values);
                }
            }
        }
        prepared
            .iter()
            .zip(logits)
            .map(|(p, l)| {
                Ok(self.finish_readout(
                    p,
                    l.into_iter().map(|v| v.context("missing early-exit readout")).collect::<Result<_>>()?,
                    true,
                ))
            })
            .collect()
    }

    fn finish(&self, p: &Prepared, letter_logits: Vec<Vec<f32>>) -> ItemResult {
        self.finish_readout(p, letter_logits, false)
    }

    fn finish_readout(&self, p: &Prepared, letter_logits: Vec<Vec<f32>>, exit: bool) -> ItemResult {
        let perms: Vec<Vec<usize>> = p.orders.iter().map(|o| o.perm.clone()).collect();
        let temperature = if p.item.uncalibrated {
            1.0
        } else {
            self.manifest.temperature_for(p.item.temp_kind(), p.item.options.len())
        };
        let (probs, p_avg, p_cal) = if self.manifest.prompt_format == PromptFormat::Two {
            let probs: Vec<Vec<f64>> = letter_logits.iter().map(|l| decision::softmax32(l)).collect();
            let p_avg = decision::canonical_average32(&perms, &probs);
            let p_cal = if self.reread.is_some() {
                reread::calibrate(&p_avg, temperature)
            } else {
                decision::calibrate32(&p_avg, temperature)
            };
            (probs, p_avg, p_cal)
        } else {
            let probs: Vec<Vec<f64>> = if exit {
                letter_logits.iter().map(|l| decision::softmax32(l)).collect()
            } else {
                letter_logits.iter().map(|l| softmax(&l.iter().map(|v| *v as f64).collect::<Vec<_>>())).collect()
            };
            let p_avg = canonical_average(&perms, &probs);
            let p_cal = calibrate(&p_avg, temperature);
            (probs, p_avg, p_cal)
        };
        ItemResult { letter_logits, probs, p_avg, temperature, p_cal }
    }

    /// Planning options of this engine, for an offline [`RequestPlanner`].
    pub fn plan_options(&self) -> PlanOptions {
        PlanOptions {
            overflow: self.overflow,
            reread: self.reread,
            mark_state: self.mark_state && self.manifest.two_way.is_none(),
            large_choice: self.large_choice,
            large_choice_strategy: self.large_choice_strategy,
        }
    }

    /// Capability snapshot of this engine's backend for offline planning.
    pub fn plan_caps(&self) -> PlanCaps {
        let mut caps = PlanCaps::from_backend(&self.backend);
        caps.thinking = self.thinking.as_ref().map(|t| t.caps.clone());
        caps
    }

    /// An offline planner of this engine's model with its own tokenizer (loaded again), options and capabilities.
    pub fn planner(&self) -> std::result::Result<RequestPlanner, PlannerLoadError> {
        RequestPlanner::load(self.manifest.clone(), self.plan_options(), self.plan_caps())
    }

    /// This engine's tokenizer, backend and stop token; host memory is accounted by its caller during execution.
    fn with_planner<R>(&self, f: impl FnOnce(&PlanContext<'_>) -> R) -> R {
        let budget = PlanBudget::unbounded();
        let caps = BackendCaps(&self.backend, self.thinking.as_ref().map(|t| &t.caps));
        let ctx =
            PlanContext::with_caps(&self.manifest, &self.tok, self.plan_options(), &caps, &budget, self.stop.as_ref());
        f(&ctx)
    }

    pub fn prepare(&self, item: Item) -> Result<Prepared> {
        self.with_planner(|p| p.prepare(item))
    }

    /// [`Engine::prepare`] with the first `orders` option orders only (1: as written; a screening group of a large
    /// choice).
    pub fn prepare_orders(&self, item: Item, orders: usize) -> Result<Prepared> {
        self.with_planner(|p| p.prepare_orders(item, orders))
    }

    /// Tokens of the prompt up to and including the state (see `PlanContext::state_len`).
    fn state_len(&self, p: &Prepared) -> Result<usize> {
        self.with_planner(|c| c.state_len(p))
    }

    /// Parse, validate and prepare a System One request without running the model.
    pub fn prepare_request(&self, body: &Value) -> Result<Vec<Prepared>, DecideError> {
        self.with_planner(|p| p.prepare_request(body)).map_err(PlanError::into_decide)
    }

    /// Validate a request and plan its questions: one readout for 2..=10 options, the grouped strategy for choice
    /// questions with 11..=255 options (when `large_choice` is on).
    pub fn plan_request(&self, body: &Value) -> Result<RequestPlan, DecideError> {
        self.plan_request_as(body, crate::request::Dialect::TypeSafe)
    }

    /// [`Engine::plan_request`] for an endpoint dialect (upstream: no model check, 2..10 options only).
    pub fn plan_request_as(&self, body: &Value, dialect: crate::request::Dialect) -> Result<RequestPlan, DecideError> {
        self.with_planner(|p| p.plan_request_as(body, dialect)).map_err(PlanError::into_decide)
    }

    /// Plan a native request under a shared option limit, preserving normal per-question error isolation.
    /// The caller can only narrow the physical model's range.
    pub fn plan_upstream_with_limit(&self, body: &Value, max_options: usize) -> Result<RequestPlan, DecideError> {
        let limit = max_options.min(self.manifest.prompt_format.max_options());
        self.with_planner(|p| p.plan_with_limit(body, crate::request::Dialect::Upstream, limit))
            .map_err(PlanError::into_decide)
    }

    /// Plan validated items (see [`Engine::plan_request`]).
    pub fn plan_items(&self, items: Vec<Item>) -> Result<RequestPlan> {
        self.with_planner(|p| p.plan_items(items)).map_err(|e| match e.into_decide() {
            DecideError::Internal(e) => e,
            other => anyhow::Error::new(other),
        })
    }

    /// Whether this engine can run background work (its backend's support for forwards of up to
    /// `forward_max_tokens`).
    pub fn background_support(&self) -> BackgroundSupport {
        if self.reread.is_some() {
            return BackgroundSupport::Unsupported(reread::UNBOUNDED.into());
        }
        if let Some(t) = &self.thinking {
            let support = t.backend.background_support(t.caps.settings.max_len);
            if !support.is_supported() {
                return support;
            }
        }
        self.backend.background_support(self.forward_max_tokens)
    }

    /// Limits of this engine's execution that bound the device shape of its forwards.
    pub fn shape_limits(&self) -> crate::planner::ShapeLimits {
        crate::planner::ShapeLimits {
            batching: self.request_batching,
            tree_max_tokens: self.tree_max_tokens,
            forward_max_tokens: self.forward_max_tokens,
            max_positions: self.manifest.config.max_positions(),
            max_options: self.manifest.prompt_format.max_options(),
            evidence_matches_prompt: self.manifest.chat_style == ChatStyle::Llama
                && self.manifest.layout == PromptLayout::Canonical,
            adaptive_orders: self.manifest.orders == OptionOrders::Auto,
        }
    }

    /// Upper bounds of the device work of running `plans` together through [`Engine::run_plans`].
    pub fn device_work_shape(
        &self,
        plans: &[&RequestPlan],
    ) -> std::result::Result<crate::planner::DeviceWorkShape, crate::planner::UnmodelledShape> {
        crate::planner::DeviceWorkShape::from_plans(plans, &self.shape_limits())
    }

    /// Transient device memory of running `plans` together on this engine's backend, or `Unknown` with the reason.
    pub fn device_work_bound(&self, plans: &[&RequestPlan]) -> crate::planner::DeviceWorkBound {
        match self.device_work_shape(plans) {
            Ok(shape) => {
                let base = self.backend.device_work_bound(&shape);
                if let Some(t) = &self.thinking {
                    if plans.iter().any(|p| crate::thinking::active_caps(p).is_some()) {
                        return crate::planner::combine_sequential_bounds(base, t.device_work_bound());
                    }
                }
                base
            }
            Err(e) => crate::planner::DeviceWorkBound::Unknown(e.to_string()),
        }
    }

    /// Stop token of the next background work: checked between engine rounds and passed to the backend, which
    /// observes it at gate entry, resume and checkpoints. `None` clears it (online work).
    pub fn set_stop_token(&mut self, stop: Option<StopToken>) -> std::result::Result<(), ExecutionError> {
        if stop.is_some() {
            if let BackgroundSupport::Unsupported(reason) = self.background_support() {
                return Err(ExecutionError::Unsupported { reason });
            }
        }
        self.backend.set_stop_token(stop.clone())?;
        if let Some(t) = &mut self.thinking {
            t.backend.set_stop_token(stop.clone())?;
        }
        self.stop = stop;
        Ok(())
    }

    /// Prepare this engine (a background fork) for background work: [`Backend::configure_background`]. Call it
    /// before setting the background work class of its devices.
    pub fn configure_background(&mut self) -> std::result::Result<(), ExecutionError> {
        if self.reread.is_some() {
            return Err(ExecutionError::Unsupported { reason: reread::UNBOUNDED.into() });
        }
        if self.backend.work_health().is_none() {
            return Err(ExecutionError::Unsupported {
                reason: "this backend reports no health of its GPU work, needed after a failed background call".into(),
            });
        }
        self.backend.configure_background()?;
        if let Some(t) = &mut self.thinking {
            if t.backend.work_health().is_none() {
                return Err(ExecutionError::Unsupported { reason: "thinking backend reports no work health".into() });
            }
            t.backend.configure_background()?;
        }
        Ok(())
    }

    /// Reset execution state before the next background micro-batch, also after an error or interruption: end any
    /// media session (its private slot), clear the stop token and release lazily freed device memory
    /// ([`Backend::release_work`]).
    ///
    /// After `run_plans` returned (`Ok` or `Err`) and this succeeded, with the backend configured by
    /// [`Engine::configure_background`] and its [`Backend::work_health`] not lost: the call's own GPU work is confirmed
    /// complete and no private device allocation of the call remains held by the engine. Device memory may still
    /// be retained by the allocator (CUDA memory pool, Metal buffer cache) for reuse; that retention is separate
    /// from the work estimate. A lost `DeviceHealth` means the end was not confirmed: memory may be retained and
    /// the device must be treated as unusable (quarantine).
    pub fn reset_execution(&mut self) -> std::result::Result<(), ExecutionError> {
        self.backend.end_media();
        self.stop = None;
        // Always drain both models, including when clearing or releasing one fails.
        let base_stop = self.backend.set_stop_token(None);
        let base_release = self.backend.release_work();
        let think = if let Some(t) = &mut self.thinking {
            let clear = t.backend.set_stop_token(None);
            let release = t.backend.release_work();
            clear.and(release)
        } else {
            Ok(())
        };
        base_stop.and(base_release).and(think)
    }

    /// `Err(Interrupted)` once the background stop token is stopped; always `Ok` online.
    fn check_stop(&self) -> Result<()> {
        if let Some(stop) = &self.stop {
            stop.check()?;
        }
        Ok(())
    }

    /// Run a plan: one round for direct questions; grouped questions get a second, final round with their strongest
    /// candidates. Returns the final (calibrated) distribution of every planned question.
    /// Evidence spans of one question (upstream `Evidence.spans`): a separate canonical prompt forward in the
    /// original option order, including when decisions use another layout; empty when no token lies in the state.
    fn evidence_for(&mut self, item: &Item) -> Result<Value> {
        ensure!(self.manifest.two_way.is_none(), "evidence requires a causal decision prompt");
        let Some(inp) =
            crate::evidence::input_format(&self.tok, &self.manifest.bos_token, item, self.manifest.prompt_format)?
        else {
            return Ok(Value::Array(vec![]));
        };
        let (ls, le) = self.backend.evidence_scores(&inp.ids, inp.t0, inp.t1)?;
        Ok(crate::evidence::spans(&ls, &le, &inp, &item.state))
    }

    pub fn run_plan(&mut self, plan: &RequestPlan) -> Result<PlanOutput> {
        Ok(self.run_plans(&[plan])?.remove(0))
    }

    /// Diagnostic/export readouts for the already prepared orders. Media encodings are request-scoped;
    /// adaptive orders are executed by `run_plan`, not added to this fixed-order export.
    pub fn run_prepared(
        &mut self,
        prepared: &[Prepared],
        media: Option<&crate::media::ProcessedMedia>,
        batching: Batching,
    ) -> Result<Vec<ItemResult>> {
        let Some(media) = media else {
            // One request: an active backend default gates all its questions together, unlike `run`.
            let policy = self.backend.early_exit_caps().map(|c| c.default_policy().to_owned());
            return self.run_with_policy(prepared, batching, policy.as_deref(), |_| 0);
        };
        self.backend.begin_media(media)?;
        let result = (|| {
            let prompts: Vec<_> =
                prepared.iter().flat_map(|p| p.orders.iter().map(|o| o.input_ids.as_slice())).collect();
            let codes: Vec<_> =
                prepared.iter().flat_map(|p| p.orders.iter().map(|o| o.letter_ids.as_slice())).collect();
            let orders: Vec<_> = prepared.iter().flat_map(|p| &p.orders).collect();
            let logits = media_readout(&mut self.backend, &orders, &prompts, &codes)?;
            anyhow::ensure!(logits.len() == prompts.len(), "media readout count mismatch");
            let mut logits = logits.into_iter();
            Ok(prepared.iter().map(|p| self.finish(p, logits.by_ref().take(p.orders.len()).collect())).collect())
        })();
        self.backend.end_media();
        result
    }

    /// Run the plans of several requests together: the questions of all plans share the forwards of each round
    /// (first round, then the final round of grouped large choices), as a server batches waiting requests.
    pub fn run_plans(&mut self, plans: &[&RequestPlan]) -> Result<Vec<PlanOutput>> {
        self.check_stop()?;
        let compact = self.manifest.compact_plan();
        for plan in plans {
            ensure!(
                plan.compact == compact,
                "request plan and engine disagree on model, execution mode or calibration"
            );
            ensure!(
                plan.isolated_prompts == self.manifest.two_way.is_some(),
                "request plan and engine disagree on two-way reading"
            );
            ensure!(plan.reread == self.reread, "request plan and engine disagree on reread settings");
        }
        let mut outputs = self.run_decision_plans(plans)?;
        self.apply_thinking(plans, &mut outputs)?;
        Ok(outputs)
    }

    fn run_decision_plans(&mut self, plans: &[&RequestPlan]) -> Result<Vec<PlanOutput>> {
        self.check_stop()?;
        // Active exits are request-local. With reread enabled, isolate media sessions too so the
        // remaining text requests can share both the first and the conditional forwards.
        let reread = self.reread.is_some();
        let isolated = |plan: &RequestPlan| {
            plan.early_exit.as_deref().is_some_and(|s| s != "off") || (reread && plan.media.is_some())
        };
        if plans.len() > 1 && plans.iter().any(|p| isolated(p)) {
            let shared: Vec<_> = plans.iter().copied().filter(|p| !isolated(p)).collect();
            let mut outputs = self.run_decision_plans(&shared)?.into_iter();
            return plans
                .iter()
                .map(|p| {
                    if isolated(p) { self.run_decision_plans(std::slice::from_ref(p))?.pop() } else { outputs.next() }
                        .context("missing isolated request output")
                })
                .collect();
        }
        if plans.iter().any(|p| p.media.is_some()) {
            let mut results = Vec::with_capacity(plans.len());
            for plan in plans {
                results.push(if plan.media.is_some() {
                    self.run_media_plan(plan)?
                } else {
                    self.run_decision_plans(&[plan])?.remove(0)
                });
            }
            return Ok(results);
        }
        let mut offs = Vec::with_capacity(plans.len());
        let all = if let [plan] = plans {
            offs.push(0);
            std::borrow::Cow::Borrowed(plan.prepared.as_slice())
        } else {
            let mut items = Vec::new();
            for p in plans {
                offs.push(items.len());
                items.extend(p.prepared.iter().cloned());
            }
            std::borrow::Cow::Owned(items)
        };
        let policy = plans.first().and_then(|p| p.early_exit.as_deref());
        // Empty plans can share an offset. Only the identity of the owning request matters for two-way reading.
        let request_of = |i| offs.partition_point(|&off| off <= i);
        let mut results = self.run_with_policy(&all, self.request_batching, policy, request_of)?;
        // A dependent prompt may overflow even after the planner's heuristic probe. Refuse its whole plan,
        // including sibling grouped questions, while keeping other requests in the batch.
        let mut context_errors = vec![Vec::new(); plans.len()];
        let mut second_tokens = vec![0usize; all.len()];
        if self.manifest.orders == OptionOrders::Auto {
            let mut reverse = Vec::new();
            let mut owners = Vec::new();
            for (pi, (plan, &off)) in plans.iter().zip(&offs).enumerate() {
                let queued = reverse.len();
                for (i, p) in all.iter().enumerate().skip(off).take(plan.prepared.len()) {
                    if p.orders.len() != 1 {
                        continue;
                    }
                    let probabilities = &results[i].p_cal;
                    let uncertain = self.auto_orders.uncertain(p.item.temp_kind(), probabilities);
                    if uncertain {
                        let mut redo = prepare_protocol(
                            &self.tok,
                            &self.manifest.bos_token,
                            p.item.clone(),
                            self.manifest.prompt_format,
                            self.manifest.chat_style,
                            self.manifest.layout,
                            2,
                            None,
                            None,
                        )?;
                        redo.orders.remove(0);
                        if let Some(error) = self.prepared_context_error(&redo, || plan.owner(i - off)) {
                            // Discard the reversed orders already queued for this plan; skip its other questions.
                            reverse.truncate(queued);
                            owners.truncate(queued);
                            context_errors[pi].push(error);
                            break;
                        }
                        redo.packed = pack_slices(&redo.prompts());
                        if self.mark_state && self.manifest.two_way.is_none() {
                            redo.state_len = self.state_len(&redo)?;
                            redo.packed.state_len = redo.state_len.min(redo.packed.prefix_len);
                        }
                        owners.push(i);
                        reverse.push(redo);
                    }
                }
            }
            self.check_stop()?;
            let rerun = self.run_with_policy(&reverse, self.request_batching, policy, |i| request_of(owners[i]))?;
            for ((i, p2), r2) in owners.into_iter().zip(&reverse).zip(rerun) {
                second_tokens[i] = p2.orders[0].input_ids.len();
                let mut both = all[i].clone();
                both.orders.extend(p2.orders.clone());
                let mut logits = results[i].letter_logits.clone();
                logits.extend(r2.letter_logits);
                results[i] = self.finish_readout(&both, logits, policy.is_some_and(|s| s != "off"));
            }
        }
        let mut rereads = if let Some(settings) = self.reread {
            // Free the flattened copy before rendering any doubled states.
            drop(all);
            self.reread_pass(settings, plans, &offs, &mut results, &mut context_errors)?
        } else {
            Vec::new()
        };
        // grouped large choices: further rounds until each has asked its final group; the questions of all plans
        // share the forwards of a round
        let strategy = self.large_choice_strategy;
        let mut large: Vec<Large> = Vec::new();
        for (pi, (plan, &off)) in plans.iter().zip(&offs).enumerate() {
            if !context_errors[pi].is_empty() {
                continue;
            }
            for q in &plan.questions {
                if let QuestionPlan::Groups { item, groups, parts } = q {
                    large.push(Large {
                        owner: pi,
                        item: item.clone(),
                        groups: groups.clone(),
                        targets: parts.iter().map(|&i| results[off + i].p_avg.clone()).collect(),
                        last: (0..groups.len()).collect(),
                        finalists: None,
                        final_p: vec![],
                        tokens: 0,
                        longest: 0,
                        prompts: 0,
                        rounds: 1,
                        first_round: self.trace_large_choice.then(|| {
                            let targets: Vec<Vec<f64>> =
                                parts.iter().map(|&i| results[off + i].p_avg.clone()).collect();
                            crate::large_choice::fit_joint(item.options.len(), groups, &targets)
                        }),
                    });
                }
            }
        }
        loop {
            let mut prep = Vec::new();
            let mut owners: Vec<(usize, Vec<usize>, bool)> = Vec::new();
            for (li, l) in large.iter().enumerate() {
                if l.finalists.is_some() || !context_errors[l.owner].is_empty() {
                    continue;
                }
                self.check_stop()?;
                let n = l.item.options.len();
                let (round, last) =
                    match crate::large_choice::next_round(&strategy, n, &l.groups, &l.targets, &l.last, l.rounds) {
                        crate::large_choice::Round::Final(f) => (vec![f], true),
                        crate::large_choice::Round::Groups(g) => (g, false),
                    };
                for g in round {
                    self.check_stop()?;
                    let mut sub = l.item.clone();
                    sub.scalar_keys = None;
                    sub.keys = g.iter().map(|&i| l.item.keys[i].clone()).collect();
                    sub.options = g.iter().map(|&i| l.item.options[i].clone()).collect();
                    let p = self.prepare_orders(sub, if last { 2 } else { strategy.screen_orders })?;
                    if let Some(error) = self.prepared_context_error(&p, || &l.item.name) {
                        // `large` is in plan order, so this plan's queued groups (also those of its other grouped
                        // questions) form the tail. Discard them all, keeping both vectors aligned.
                        while owners.last().is_some_and(|&(queued, _, _)| large[queued].owner == l.owner) {
                            owners.pop();
                            prep.pop();
                        }
                        context_errors[l.owner].push(error);
                        break;
                    }
                    prep.push(p);
                    owners.push((li, g, last));
                }
            }
            if prep.is_empty() {
                break;
            }
            self.check_stop()?;
            let res = self.run_with_policy(&prep, self.request_batching, policy, |i| large[owners[i].0].owner)?;
            for l in large.iter_mut() {
                if l.finalists.is_none() && context_errors[l.owner].is_empty() {
                    l.last.clear();
                    l.rounds += 1;
                }
            }
            for (((li, g, last), r), p) in owners.into_iter().zip(res).zip(&prep) {
                let l = &mut large[li];
                l.tokens += p.orders.iter().map(|o| o.input_ids.len()).sum::<usize>();
                l.longest = p.orders.iter().map(|o| o.input_ids.len()).fold(l.longest, usize::max);
                l.prompts += p.orders.len();
                l.last.push(l.groups.len());
                if last {
                    l.finalists = Some(g.clone());
                    l.final_p = r.p_cal.clone();
                }
                l.groups.push(g);
                l.targets.push(r.p_avg);
            }
        }
        let mut li = 0;
        let mut outs = Vec::with_capacity(plans.len());
        for (pi, (plan, &off)) in plans.iter().zip(&offs).enumerate() {
            if !context_errors[pi].is_empty() {
                while large.get(li).is_some_and(|l| l.owner == pi) {
                    li += 1;
                }
                outs.push(PlanOutput { context_errors: std::mem::take(&mut context_errors[pi]), ..Default::default() });
                continue;
            }
            let mut finals = Vec::with_capacity(plan.questions.len());
            let end = off + plan.prepared.len();
            let second_order_branches = (self.manifest.orders == OptionOrders::Auto)
                .then(|| second_tokens[off..end].iter().filter(|n| **n > 0).count());
            let mut final_round_tokens = second_tokens[off..end].iter().sum();
            let mut longest_prompt_tokens = plan
                .prepared
                .iter()
                .flat_map(|p| &p.orders)
                .map(|o| o.input_ids.len())
                .chain(second_tokens[off..end].iter().copied())
                .max()
                .unwrap_or(0);
            let mut extra_prompts = 0;
            let mut finalists = Vec::with_capacity(plan.questions.len());
            let mut first_round = Vec::with_capacity(plan.questions.len());
            for q in &plan.questions {
                let mut fin = None;
                let mut first = None;
                match q {
                    QuestionPlan::Direct(i) => {
                        finals.push((plan.prepared[*i].item.clone(), results[off + *i].p_cal.clone()))
                    }
                    QuestionPlan::Fixed(item) => finals.push((item.clone(), vec![1.0])),
                    QuestionPlan::Multi { item, parts } => {
                        finals.push((item.clone(), parts.iter().map(|&i| results[off + i].p_cal[0]).collect()))
                    }
                    QuestionPlan::Groups { item, .. } => {
                        let l = &large[li];
                        li += 1;
                        final_round_tokens += l.tokens;
                        longest_prompt_tokens = longest_prompt_tokens.max(l.longest);
                        extra_prompts += l.prompts;
                        let f = l.finalists.clone().unwrap_or_default();
                        let t = self.manifest.temperature(item.temp_kind());
                        let p = crate::large_choice::answer(
                            &strategy,
                            item.options.len(),
                            &l.groups,
                            &l.targets,
                            &f,
                            &l.final_p,
                            |x| calibrate(x, t),
                        );
                        fin = Some(f);
                        first = l.first_round.clone();
                        finals.push((item.clone(), p));
                    }
                }
                finalists.push(fin);
                first_round.push(first);
            }
            let mut evidence = Vec::with_capacity(finals.len());
            if finals.iter().any(|(item, _)| item.evidence) {
                self.check_stop()?;
            }
            for (item, _) in &finals {
                evidence.push(if item.evidence { Some(self.evidence_for(item)?) } else { None });
            }
            let mut out = PlanOutput {
                context_errors: Vec::new(),
                longest_prompt_tokens,
                finals,
                final_round_tokens,
                extra_prompts,
                finalists,
                first_round,
                evidence,
                second_order_branches,
                ..Default::default()
            };
            if let Some(usage) = rereads.get_mut(pi) {
                out.include_reread(std::mem::take(usage));
            }
            outs.push(out);
        }
        Ok(outs)
    }

    /// Run one shared batch of uncertain text branches or a single request's higher-detail image pass.
    /// The initial and adaptive orders have already been merged into each first readout.
    fn reread_pass(
        &mut self,
        settings: reread::Settings,
        plans: &[&RequestPlan],
        offsets: &[usize],
        first: &mut [ItemResult],
        errors: &mut [Vec<crate::request::FieldError>],
    ) -> Result<Vec<reread::Usage>> {
        let mut usage = vec![reread::Usage::default(); plans.len()];
        let mut prepared = Vec::new();
        let mut owners = Vec::new();
        let mut images = None;
        for (pi, (plan, &off)) in plans.iter().zip(offsets).enumerate() {
            if !errors[pi].is_empty() {
                continue;
            }
            if plan.media.is_none()
                && plan.prepared.iter().flat_map(|p| &p.orders).any(|o| o.input_ids.len() > settings.max_tokens)
            {
                continue;
            }
            let mut candidates = settings.candidates(plan, &first[off..off + plan.prepared.len()]).peekable();
            if candidates.peek().is_none() {
                continue;
            }
            let layout = if let Some(media) = &plan.media {
                ensure!(plans.len() == 1, "media reread requires one isolated request");
                let Some(budget) = settings.higher_image_budget() else { continue };
                if media.high_detail || media.image_count() == 0 {
                    continue;
                }
                let processor = self.backend.media_processor().context("missing image processor for reread")?;
                images = Some(processor.reread_images(media, budget)?);
                PromptLayout::Canonical
            } else {
                PromptLayout::StateTwice
            };
            for (qi, i) in candidates {
                let orders = first[off + i].probs.len();
                if let Some(error) = images.as_ref().and_then(|m| usage[pi].asset_error(m, &plan.prepared[i], orders)) {
                    errors[pi].push(error);
                    return Ok(usage);
                }
                // No state-cache cut for state_twice. The first read's actual order count includes
                // the reverse only on branches that ran it, including with --orders auto.
                let redo = prepare_protocol(
                    &self.tok,
                    &self.manifest.bos_token,
                    plan.prepared[i].item.clone(),
                    self.manifest.prompt_format,
                    self.manifest.chat_style,
                    layout,
                    orders,
                    images.as_ref(),
                    None,
                )?;
                if let Some(error) = self.prepared_context_error(&redo, || plan.owner(i)) {
                    if images.is_some() {
                        // Media never truncates. Refuse before starting the higher-detail session.
                        errors[pi].push(error);
                        return Ok(usage);
                    }
                    // A doubled state may overflow even though the original prompt fit.
                    continue;
                }
                usage[pi].record(qi, &redo, images.as_ref());
                owners.push(off + i);
                prepared.push(redo);
            }
        }
        if !prepared.is_empty() {
            self.check_stop()?;
            let second = if let Some(media) = &images {
                self.run_prepared(&prepared, Some(media), self.request_batching)?
            } else {
                // Active early-exit requests were isolated by run_decision_plans. Two-way models
                // cannot use the state_twice layout.
                let policy = plans.first().and_then(|p| p.early_exit.as_deref());
                self.run_with_policy(&prepared, self.request_batching, policy, |_| 0)?
            };
            for (i, result) in owners.into_iter().zip(second) {
                first[i].p_cal = settings.combine(&first[i], result)?;
            }
        }
        Ok(usage)
    }

    fn prepared_context_error<'a>(
        &self,
        prepared: &Prepared,
        owner: impl FnOnce() -> &'a str,
    ) -> Option<crate::request::FieldError> {
        let limit = self.manifest.config.max_positions();
        let longest = prepared.orders.iter().map(|o| o.input_ids.len()).max().unwrap_or(0);
        (longest > limit).then(|| crate::planner::context_error(owner(), longest, limit, &self.manifest.name))
    }

    fn run_media_plan(&mut self, plan: &RequestPlan) -> Result<PlanOutput> {
        let media = plan.media.as_deref().ok_or_else(|| anyhow::anyhow!("missing media plan"))?;
        self.check_stop()?;
        self.backend.begin_media(media)?;
        let result = (|| -> Result<(PlanOutput, Vec<ItemResult>)> {
            self.check_stop()?;
            let prompts: Vec<&[u32]> =
                plan.prepared.iter().flat_map(|p| p.orders.iter().map(|o| o.input_ids.as_slice())).collect();
            let codes: Vec<&[u32]> =
                plan.prepared.iter().flat_map(|p| p.orders.iter().map(|o| o.letter_ids.as_slice())).collect();
            let orders: Vec<_> = plan.prepared.iter().flat_map(|p| &p.orders).collect();
            let mut asset_media_tokens = media.asset_markers.as_ref().map(|_| asset_tokens(&orders, media));
            let logits = media_readout(&mut self.backend, &orders, &prompts, &codes)?;
            anyhow::ensure!(logits.len() == prompts.len(), "media backend readout count mismatch");
            let mut logits = logits.into_iter();
            let mut results: Vec<ItemResult> =
                plan.prepared.iter().map(|p| self.finish(p, logits.by_ref().take(p.orders.len()).collect())).collect();
            let mut longest_prompt_tokens = prompts.iter().map(|p| p.len()).max().unwrap_or(0);
            let mut extra_tokens = 0;
            let mut second = 0;
            if self.manifest.orders == OptionOrders::Auto {
                let mut redo = Vec::new();
                let mut owners = Vec::new();
                for (i, p) in plan.prepared.iter().enumerate() {
                    let values = &results[i].p_cal;
                    let uncertain = self.auto_orders.uncertain(p.item.temp_kind(), values);
                    if uncertain {
                        let mut reverse = prepare_protocol(
                            &self.tok,
                            &self.manifest.bos_token,
                            p.item.clone(),
                            self.manifest.prompt_format,
                            self.manifest.chat_style,
                            self.manifest.layout,
                            2,
                            Some(media),
                            None,
                        )?;
                        reverse.orders.remove(0);
                        if let Some(error) = self.prepared_context_error(&reverse, || plan.owner(i)) {
                            return Ok((PlanOutput { context_errors: vec![error], ..Default::default() }, Vec::new()));
                        }
                        owners.push(i);
                        redo.push(reverse);
                    }
                }
                if !redo.is_empty() {
                    self.check_stop()?;
                }
                let prompts: Vec<&[u32]> = redo.iter().map(|p| p.orders[0].input_ids.as_slice()).collect();
                let codes: Vec<&[u32]> = redo.iter().map(|p| p.orders[0].letter_ids.as_slice()).collect();
                longest_prompt_tokens = longest_prompt_tokens.max(prompts.iter().map(|p| p.len()).max().unwrap_or(0));
                let orders: Vec<_> = redo.iter().map(|p| &p.orders[0]).collect();
                if let Some(tokens) = &mut asset_media_tokens {
                    *tokens += asset_tokens(&orders, media);
                }
                let logits = media_readout(&mut self.backend, &orders, &prompts, &codes)?;
                anyhow::ensure!(logits.len() == redo.len(), "media backend reverse readout count mismatch");
                for ((i, p2), logits) in owners.into_iter().zip(&redo).zip(logits) {
                    extra_tokens += p2.orders[0].input_ids.len();
                    second += 1;
                    let mut both = plan.prepared[i].clone();
                    both.orders.extend(p2.orders.clone());
                    let mut all = results[i].letter_logits.clone();
                    all.push(logits);
                    results[i] = self.finish(&both, all);
                }
            }
            let media_tokens = asset_media_tokens.unwrap_or_else(|| {
                media.items.iter().map(crate::media::Input::soft_tokens).sum::<usize>() * (prompts.len() + second)
            });
            let n = plan.questions.len();
            let out = PlanOutput {
                media_tokens,
                longest_prompt_tokens,
                finals: Vec::with_capacity(n),
                final_round_tokens: extra_tokens,
                extra_prompts: second,
                finalists: vec![None; n],
                first_round: vec![None; n],
                evidence: vec![None; n],
                second_order_branches: (self.manifest.orders == OptionOrders::Auto).then_some(second),
                ..Default::default()
            };
            Ok((out, results))
        })();
        self.backend.end_media();
        let (mut out, mut results) = result?;
        if !out.context_errors.is_empty() {
            return Ok(out);
        }
        if let Some(settings) = self.reread.filter(|r| r.image.is_some()) {
            let mut usage =
                self.reread_pass(settings, &[plan], &[0], &mut results, std::slice::from_mut(&mut out.context_errors))?;
            if !out.context_errors.is_empty() {
                return Ok(out);
            }
            out.include_reread(usage.pop().context("missing media reread usage")?);
        }
        for question in &plan.questions {
            match question {
                QuestionPlan::Direct(i) => out.finals.push((plan.prepared[*i].item.clone(), results[*i].p_cal.clone())),
                QuestionPlan::Multi { item, parts } => {
                    out.finals.push((item.clone(), parts.iter().map(|&i| results[i].p_cal[0]).collect()))
                }
                QuestionPlan::Fixed(item) => out.finals.push((item.clone(), vec![1.0])),
                QuestionPlan::Groups { .. } => anyhow::bail!("grouped large choices are not supported with media"),
            }
        }
        Ok(out)
    }

    fn apply_thinking(&mut self, plans: &[&RequestPlan], outputs: &mut [PlanOutput]) -> Result<()> {
        use crate::thinking::{eligible, recalibrate_item, ThinkMode};
        let Some(thinking) = &mut self.thinking else { return Ok(()) };
        for (plan, out) in plans.iter().zip(outputs) {
            out.thoughts = vec![None; out.finals.len()];
            if plan.thinking.mode == ThinkMode::Off
                || plan.truncated.is_some()
                || plan.media.is_some()
                || !out.context_errors.is_empty()
            {
                continue;
            }
            // Complete p1 answer validation too (e.g. act without a required defer action) before any generation.
            if plan_response(&self.manifest.name, plan, out).is_err() {
                // Keep p1 untouched: final serialization reports its original per-request error, without failing
                // unrelated requests that shared the base forwards.
                continue;
            }
            for (i, (item, probabilities)) in out.finals.iter_mut().enumerate() {
                if !matches!(plan.questions[i], QuestionPlan::Direct(_)) || !eligible(item) {
                    continue;
                }
                let confidence = probabilities.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let threshold = self.manifest.certified("0.05", item.temp_kind());
                if plan.thinking.mode == ThinkMode::Auto && threshold.is_some_and(|t| confidence >= t) {
                    continue;
                }
                let mut thought = match thinking.think(item, self.stop.as_ref()).and_then(|thought| {
                    out.think_tokens =
                        out.think_tokens.checked_add(thought.tokens).context("thinking output count overflow")?;
                    Ok(thought)
                }) {
                    Ok(thought) => thought,
                    Err(error) => {
                        // Cooperative stops and unconfirmed device work still abort the call for stop/drain
                        // and quarantine. Other failures belong only to this request, after its completed P1.
                        if crate::execution::interrupted(&error).is_some()
                            || thinking.backend.work_health().is_some_and(|h| h.is_lost())
                        {
                            return Err(error);
                        }
                        out.thinking_error = Some(format!("{error:#}"));
                        break;
                    }
                };
                let Some(p2) = thought.probabilities else {
                    out.thoughts[i] = Some(thought.details);
                    continue;
                };
                thought.details["no_think"] = json!({
                    "probabilities": item.keys.iter().cloned().zip(probabilities.iter().map(|p| json!(p))).collect::<serde_json::Map<String, Value>>(),
                    "confidence": confidence,
                });
                if !plan.thinking.text {
                    thought.details.as_object_mut().map(|m| m.remove("text"));
                }
                out.think_questions += 1;
                *probabilities = p2;
                recalibrate_item(item, &thinking.manifest);
                if let Some(mut policy) = plan.options.as_ref().and_then(|o| o.policy(&item.name)).cloned() {
                    policy.recalibrate(&thinking.manifest);
                    out.thought_policies.insert(item.name.clone(), policy);
                }
                out.thoughts[i] = Some(thought.details);
            }
        }
        Ok(())
    }

    /// Run a complete request, including dependent rounds and conditional second reads.
    pub fn decide(&mut self, body: &Value) -> Result<Value, DecideError> {
        self.decide_as(body, crate::request::Dialect::TypeSafe)
    }

    /// Lightweight rank planner using this engine's existing tokenizer and limits.
    pub fn rank_settings(&self) -> crate::ranking::Settings {
        crate::ranking::Settings {
            model: self.manifest.name.clone(),
            max_options: self.manifest.prompt_format.max_options(),
            context: self.manifest.config.max_positions(),
            tokenizer: self.tok.clone(),
            thinking: self.thinking.as_ref().map(|t| t.caps.clone()),
            early_exit: self.backend.early_exit_caps().cloned(),
            orders: self.manifest.orders,
            max_prompt_bytes: crate::budget::MAX_TEXT_BYTES,
        }
    }

    /// [`Engine::decide`] with the conventions of an endpoint dialect.
    pub fn decide_as(&mut self, body: &Value, dialect: crate::request::Dialect) -> Result<Value, DecideError> {
        if dialect == crate::request::Dialect::Upstream && crate::ranking::needs_session(body) {
            let mut session = self.rank_settings().start(body.clone(), crate::rank::MAX_CANDIDATES)?;
            while let Some((part, sub)) = session.work()? {
                session.accept(part, self.decide_ordinary(&sub, dialect))?;
            }
            return session.finish();
        }
        self.decide_ordinary(body, dialect)
    }

    fn decide_ordinary(&mut self, body: &Value, dialect: crate::request::Dialect) -> Result<Value, DecideError> {
        let plan = self.plan_request_as(body, dialect)?;
        let finals = self.run_plan(&plan)?;
        plan_response(&self.manifest.name, &plan, &finals)
    }

    /// Like [`Engine::decide`], with host/backend timing in milliseconds (not part of the System One response).
    pub fn decide_timed(&mut self, body: &Value) -> Result<(Value, Value), DecideError> {
        let t0 = Instant::now();
        let plan = self.plan_request(body)?;
        let t1 = Instant::now();
        let finals = self.run_plan(&plan)?;
        let t2 = Instant::now();
        let resp = plan_response(&self.manifest.name, &plan, &finals)?;
        let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
        Ok((resp, json!({"prepare_ms": ms(t0, t1), "forward_ms": ms(t1, t2), "total_ms": ms(t0, Instant::now())})))
    }
}

/// Greedy shared-prefix rows in the given `order`, each about `max_tokens` long at most (a single longer question gets
/// its own row; [`TrieSize`] ignores the trie depth limit).
fn tree_rows(prepared: &[Prepared], order: &[usize], max_tokens: usize) -> Vec<(Vec<usize>, Packed)> {
    let row = |idx: &[usize]| -> Packed {
        let prompts: Vec<_> = idx.iter().flat_map(|&i| &prepared[i].orders).map(|o| o.input_ids.as_slice()).collect();
        let mut p = pack_slices(&prompts);
        p.state_len = idx.iter().map(|&i| prepared[i].state_len).min().unwrap_or(0).min(p.prefix_len);
        p
    };
    let mut rows = Vec::new();
    let mut cur: Vec<usize> = Vec::new();
    let mut size = TrieSize::default();
    for &i in order {
        let prompts = prepared[i].prompts();
        if !cur.is_empty() && size.tokens + size.growth(&prompts) > max_tokens {
            let r = row(&cur);
            rows.push((std::mem::take(&mut cur), r));
            size = TrieSize::default();
        }
        cur.push(i);
        size.insert(&prompts);
    }
    if !cur.is_empty() {
        let r = row(&cur);
        rows.push((cur, r));
    }
    rows
}

impl Prepared {
    /// Token ids of the option-order prompts.
    pub fn prompts(&self) -> Vec<&[u32]> {
        self.orders.iter().map(|o| o.input_ids.as_slice()).collect()
    }
}

pub fn prepare(tok: &BasalTokenizer, bos: &str, item: Item) -> Result<Prepared> {
    prepare_format(tok, bos, item, PromptFormat::One)
}

pub fn prepare_format(tok: &BasalTokenizer, bos: &str, item: Item, fmt: PromptFormat) -> Result<Prepared> {
    prepare_format_with_layout(tok, bos, item, fmt, PromptLayout::Canonical)
}

/// Offline Llama preparation with an explicit layout. Model-aware callers can use [`RequestPlanner`].
pub fn prepare_format_with_layout(
    tok: &BasalTokenizer,
    bos: &str,
    item: Item,
    fmt: PromptFormat,
    layout: PromptLayout,
) -> Result<Prepared> {
    prepare_protocol(tok, bos, item, fmt, ChatStyle::Llama, layout, 2, None, None)
}

/// Upper bound of a rendered prompt of `item` with `opts` (template text, the item's strings and media
/// placeholders), doubled for string growth.
fn render_bound(
    bos: &str,
    state: &str,
    question: &str,
    opts: &[&str],
    media: Option<&crate::media::ProcessedMedia>,
) -> u64 {
    let text = state.len() + question.len() + opts.iter().map(|o| o.len() + 8).sum::<usize>();
    let placeholders: usize = media.map_or(0, |m| {
        m.items
            .iter()
            .map(|x| match x {
                crate::media::Input::Image(x) => 16 + 9 * x.soft_tokens,
                crate::media::Input::Audio(x) => 16 + 9 * x.soft_tokens,
            })
            .sum()
    });
    // the prompt templates are smaller than 16 KiB; asset substitution may repeat placeholders per marker
    let markers = media.and_then(|m| m.asset_markers.as_ref()).map_or(1, |v| v.len().max(1));
    (16384 + bos.len() + 2 * text + placeholders * markers) as u64 * 2
}

/// Prepare the option-order prompts of `item`. With a bounded `budget` every allocation of the prompts, token ids
/// and packed row is reserved before it is made (retained until the end of the plan); the tokenizer's transient
/// allocations are reserved for the duration of each encode. `None` keeps the online path without accounting.
#[expect(
    clippy::too_many_arguments,
    reason = "One internal preparation boundary for model protocol and bounded allocations"
)]
pub(crate) fn prepare_protocol(
    tok: &BasalTokenizer,
    bos: &str,
    mut item: Item,
    fmt: PromptFormat,
    chat: ChatStyle,
    layout: PromptLayout,
    order_count: usize,
    media: Option<&crate::media::ProcessedMedia>,
    budget: Option<&PlanBudget>,
) -> Result<Prepared> {
    layout.validate(fmt)?;
    ensure!(media.is_none() || layout == PromptLayout::Canonical, "images and audio require the canonical layout");
    item.prompt_format = fmt;
    let k = item.options.len();
    // At most one three-byte zero-width space per input byte (including overlapping matches), with
    // room for string growth. Only user fields are escaped, never chat or media control tokens.
    let _escaped = if let Some(b) = budget {
        let text = item.state.len() + item.question.len() + item.options.iter().map(String::len).sum::<usize>();
        Some(b.reserve(PlanStage::Tokens, (text as u64).saturating_mul(8).saturating_add(k as u64 * 64))?)
    } else {
        None
    };
    let state = tok.defang(&item.state);
    let question = tok.defang(&item.question);
    let options: Vec<_> = item.options.iter().map(|o| tok.defang(o)).collect();
    let mut orders = Vec::new();
    for perm in decision::orders(k).into_iter().take(order_count) {
        let opts: Vec<&str> = perm.iter().map(|&j| options[j].as_ref()).collect();
        let mut rendered = match budget {
            Some(b) => Some(b.reserve(PlanStage::Tokens, render_bound(bos, &state, &question, &opts, media))?),
            None => None,
        };
        let mut asset_order = None;
        let prompt = match media {
            Some(media) if media.asset_markers.is_some() => {
                let raw = render_model_with_layout(chat, fmt, layout, bos, &state, &question, &opts, item.lang)?;
                let (prompt, indices) = crate::systemone::substitute(
                    &raw,
                    media.asset_markers.as_deref().unwrap_or_default(),
                    &media.placeholders(),
                )?;
                asset_order = Some(indices);
                prompt
            }
            Some(media) => crate::prompt::render_media(chat, fmt, bos, &state, &question, &opts, item.lang, media)?,
            None => render_model_with_layout(chat, fmt, layout, bos, &state, &question, &opts, item.lang)?,
        };
        let (ids, transient) = match (budget, rendered.as_mut()) {
            (Some(b), Some(r)) => {
                r.fit(PlanStage::Tokens, prompt.capacity() as u64)?;
                let len = prompt.len() as u64;
                // token ids (at most one per byte) and letter ids stay with the plan
                let ids = b.reserve(PlanStage::Tokens, len.saturating_mul(4).saturating_add(64))?;
                let transient = b.reserve(
                    PlanStage::Tokens,
                    len.saturating_mul(TOKENIZER_BYTES_PER_BYTE).saturating_add(len.saturating_mul(2)),
                )?;
                (Some(ids), Some(transient))
            }
            _ => (None, None),
        };
        let input_ids = tok.encode(&prompt)?;
        ensure!(!input_ids.is_empty(), "empty decision prompt after tokenization");
        let Some(letter_ids) = tok.code_ids(fmt, &prompt, &input_ids, k)? else {
            bail!("option letters are not single tokens for this tokenizer ({k} options)");
        };
        drop(transient);
        if let (Some(mut ids), Some(r)) = (ids, rendered) {
            ids.fit(
                PlanStage::Tokens,
                ((input_ids.capacity() + letter_ids.capacity()) * 4 + perm.capacity() * 8) as u64,
            )?;
            ids.retain();
            r.retain();
        }
        orders.push(OrderJob { perm, prompt, input_ids, letter_ids, asset_order });
    }
    let packed_reservation = match budget {
        Some(b) => {
            let tokens: u64 = orders.iter().map(|o| o.input_ids.len() as u64).sum();
            Some(
                b.reserve(PlanStage::Packed, tokens.saturating_mul(32).saturating_add(orders.len() as u64 * 16 + 256))?,
            )
        }
        None => None,
    };
    let packed = pack_slices(&orders.iter().map(|o| o.input_ids.as_slice()).collect::<Vec<_>>());
    if let Some(r) = packed_reservation {
        r.retain();
    }
    Ok(Prepared { item, orders, packed, state_len: 0 })
}

/// A grouped large choice between rounds: the groups asked so far with their distributions (`p_avg`), the groups of
/// the latest round, and the final group with its calibrated readout once asked.
struct Large {
    /// Index of the request plan: one failed question cancels all further work of that plan.
    owner: usize,
    item: Item,
    groups: Vec<Vec<usize>>,
    targets: Vec<Vec<f64>>,
    last: Vec<usize>,
    finalists: Option<Vec<usize>>,
    final_p: Vec<f64>,
    tokens: usize,
    /// Longest prompt of the rounds after the first.
    longest: usize,
    prompts: usize,
    rounds: usize,
    first_round: Option<Vec<f64>>,
}

/// Answers of a planned request, including prompt tokens of all rounds after the first.
#[derive(Default)]
pub struct PlanOutput {
    thought_policies: std::collections::HashMap<String, crate::risk::Policy>,
    thoughts: Vec<Option<Value>>,
    think_tokens: usize,
    think_questions: usize,
    /// Full cause-chain text of a request-local thinking failure, preserved for repeated response building.
    thinking_error: Option<String>,
    /// Context refusal of this plan only; no partial answers are served.
    context_errors: Vec<crate::request::FieldError>,
    /// Count all media occurrences at the actual budget of each read.
    media_tokens: usize,
    /// Sorted in question order, present even for zero branches when the pass was enabled.
    reread_questions: Option<Vec<usize>>,
    pub finals: Vec<(Item, Vec<f64>)>,
    pub second_order_branches: Option<usize>,
    /// Longest executed prompt, including adaptive orders and second reads.
    pub longest_prompt_tokens: usize,
    pub final_round_tokens: usize,
    /// Additional prompts (grouped large choices, adaptive orders and second reads).
    pub extra_prompts: usize,
    /// Final group of each grouped large choice (same order as `finals`).
    pub finalists: Vec<Option<Vec<usize>>>,
    /// Joint fit after the first round of each grouped large choice, with [`Engine::trace_large_choice`].
    pub first_round: Vec<Option<Vec<f64>>>,
    /// Evidence spans per question (same order as `finals`), for questions that asked for them.
    pub evidence: Vec<Option<Value>>,
}

/// How one question of a request is answered.
#[derive(Clone, Debug)]
pub enum QuestionPlan {
    /// One letter readout (index into `RequestPlan::prepared`).
    Direct(usize),
    /// A choice or score question with a single option: probability 1, no readout.
    Fixed(Item),
    /// Grouped strategy for 11..=255 choice options: `parts[k]` answers `groups[k]`.
    Groups { item: Item, groups: Vec<Vec<usize>>, parts: Vec<usize> },
    /// `multi`: `parts[k]` is the yes/no branch of label k.
    Multi { item: Item, parts: Vec<usize> },
}

#[derive(Clone, Debug)]
pub struct RequestPlan {
    pub(crate) options: Option<Box<crate::options::Options>>,
    /// Image preparation and background admission depend on these settings.
    pub(crate) reread: Option<reread::Settings>,
    /// A two-way model charges and executes each option order separately even when the record falls back.
    pub(crate) isolated_prompts: bool,
    /// A plan can freeze calibrated thresholds before a diagnostic backend is selected.
    pub(crate) compact: Option<Box<crate::manifest::CompactPlan>>,
    /// Effective trained-exit policy frozen at planning, None for a plain backend.
    pub early_exit: Option<String>,
    pub thinking: crate::thinking::ThinkRequest,
    pub(crate) thinking_caps: Option<crate::thinking::ThinkCaps>,
    pub prepared: Vec<Prepared>,
    pub questions: Vec<QuestionPlan>,
    /// Answer conventions of the endpoint.
    pub dialect: crate::request::Dialect,
    pub calibration_unvalidated: bool,
    pub media: Option<Arc<crate::media::ProcessedMedia>>,
    pub truncated: Option<crate::overflow::Truncation>,
    /// With adaptive option orders: token lengths of the reversed-order prompts an uncertain first-round answer may
    /// run (computed by the context check, which tokenizes both orders anyway); bounds the device shape of that
    /// round ([`crate::planner::DeviceWorkShape`]).
    pub(crate) auto_reverse: Option<crate::planner::ReverseTokens>,
}

impl RequestPlan {
    /// Resolve a branch via the plan, never by parsing a user-supplied name. Only used on errors.
    pub(crate) fn owner(&self, index: usize) -> &str {
        for question in &self.questions {
            if let QuestionPlan::Multi { item, parts } = question {
                if parts.contains(&index) {
                    return &item.name;
                }
            }
        }
        &self.prepared[index].item.name
    }
}

/// `meta.think` of an enabled server's answer: `tokens` of a successful thought, otherwise unused (off, ineligible,
/// skipped).
fn set_think_meta(answer: &mut Value, tokens: Option<u64>) {
    if !answer["meta"].is_object() {
        answer["meta"] = json!({});
    }
    answer["meta"]["think"] = json!({"used": tokens.is_some(), "tokens": tokens.unwrap_or(0)});
}

impl PlanOutput {
    fn include_reread(&mut self, usage: reread::Usage) {
        self.media_tokens += usage.media_tokens;
        self.reread_questions = Some(usage.questions);
        self.extra_prompts += usage.prompts;
        self.final_round_tokens += usage.tokens;
        self.longest_prompt_tokens = self.longest_prompt_tokens.max(usage.longest);
    }

    pub(crate) fn policy<'a>(
        &'a self,
        options: &'a crate::options::Options,
        name: &str,
    ) -> Option<&'a crate::risk::Policy> {
        self.thought_policies.get(name).or_else(|| options.policy(name))
    }
}
pub fn plan_response(model: &str, plan: &RequestPlan, out: &PlanOutput) -> Result<Value, DecideError> {
    if !out.context_errors.is_empty() {
        return Err(DecideError::Unsupported(out.context_errors.clone()));
    }
    if let Some(error) = &out.thinking_error {
        return Err(DecideError::Internal(anyhow::anyhow!(error.clone())));
    }
    let mut answers = serde_json::Map::new();
    let mut rereads = out.reread_questions.iter().flatten().copied().peekable();
    for (i, ((it, p), ev)) in out.finals.iter().zip(&out.evidence).enumerate() {
        let a = crate::decision::answer_checked(it, p, plan.dialect).map_err(|msg| {
            DecideError::Validation(vec![crate::request::FieldError::new(
                vec!["body".into(), "questions".into(), it.name.clone().into()],
                msg,
                "value_error",
            )])
        })?;
        let mut a = a;
        let thought = out.thoughts.get(i).and_then(Option::as_ref);
        let thought_tokens = thought.and_then(|t| t["tokens"].as_u64());
        // A successful thought replaces the answer. A skipped thought keeps the reread annotation.
        if rereads.next_if_eq(&i).is_some() && thought_tokens.is_none() {
            a["reread"] = true.into();
        }
        if let (Some(ev), Some(obj)) = (ev, a.as_object_mut()) {
            obj.insert("evidence".into(), ev.clone());
        }
        if plan.calibration_unvalidated && thought_tokens.is_none() {
            a["calibration"] = "unvalidated".into();
        }
        if let Some(thought) = thought {
            a["think"] = thought.clone();
        }
        if plan.thinking.enabled {
            set_think_meta(&mut a, thought_tokens);
        }
        if let Some(policy) = plan.options.as_ref().and_then(|o| out.policy(o, &it.name)) {
            policy.apply(&mut a);
        }
        answers.insert(it.name.clone(), a);
    }
    let branches: usize = plan
        .questions
        .iter()
        .map(|q| match q {
            QuestionPlan::Multi { parts, .. } => parts.len(),
            QuestionPlan::Fixed(_) => 0,
            _ => 1,
        })
        .sum();
    let input_tokens: usize =
        plan.prepared.iter().flat_map(|p| &p.orders).map(|o| o.input_ids.len()).sum::<usize>() + out.final_round_tokens;
    let mut response = json!({"model": model, "answers": null, "usage": {"input_tokens": input_tokens, "output_tokens": 0,
                                                             "questions": plan.questions.len(), "branches": branches}});
    response["answers"] = Value::Object(answers);
    response["usage"]["longest_prompt_tokens"] = out.longest_prompt_tokens.into();
    if plan.thinking.enabled {
        response["usage"]["think_questions"] = out.think_questions.into();
        response["usage"]["output_tokens"] = out.think_tokens.into();
        if out.think_questions != 0 {
            response["usage"]["reasoning_tokens"] = out.think_tokens.into();
        }
    }
    if let Some(truncated) = plan.truncated {
        response["usage"]["truncated"] = json!(truncated);
    }
    if let Some(n) = out.second_order_branches {
        response["usage"]["second_order_branches"] = n.into();
    }
    if let Some(questions) = &out.reread_questions {
        response["usage"]["reread_branches"] = questions.len().into();
    }
    if let Some(media) = &plan.media {
        for answer in response["answers"].as_object_mut().into_iter().flat_map(|m| m.values_mut()) {
            answer["calibration"] = if plan.calibration_unvalidated { "unvalidated" } else { "text" }.into();
        }
        response["usage"]["media"] = json!({"images":media.image_count(),"audio":media.audio_count(),"media_tokens":out.media_tokens,"detail":if media.high_detail {"high"} else {"default"}});
    }
    if let Some(options) = &plan.options {
        options.complete(&mut response, out);
    }
    Ok(response)
}

pub fn response(model: &str, prepared: &[Prepared], results: &[ItemResult]) -> Value {
    let answers: serde_json::Map<String, Value> =
        prepared.iter().zip(results).map(|(p, r)| (p.item.name.clone(), answer(&p.item, &r.p_cal))).collect();
    // Upstream counts the tokens of every option-order prompt; no text is generated.
    let input_tokens: usize = prepared.iter().flat_map(|p| &p.orders).map(|o| o.input_ids.len()).sum();
    json!({"model": model, "answers": answers, "usage": {"input_tokens": input_tokens, "output_tokens": 0}})
}

fn media_readout<B: Backend>(
    backend: &mut B,
    orders: &[&OrderJob],
    prompts: &[&[u32]],
    codes: &[&[u32]],
) -> Result<Vec<Vec<f32>>> {
    if orders.is_empty() {
        return Ok(Vec::new());
    }
    if orders.iter().any(|o| o.asset_order.is_some()) {
        let mapping: Vec<&[usize]> = orders
            .iter()
            .map(|o| o.asset_order.as_deref())
            .collect::<Option<_>>()
            .ok_or_else(|| anyhow::anyhow!("cannot mix native and positioned media in one session"))?;
        backend.asset_logits(prompts, codes, &mapping)
    } else {
        backend.media_logits(prompts, codes)
    }
}

fn asset_tokens(orders: &[&OrderJob], media: &crate::media::ProcessedMedia) -> usize {
    orders.iter().flat_map(|o| o.asset_order.iter().flatten()).map(|&i| media.items[i].soft_tokens()).sum()
}
