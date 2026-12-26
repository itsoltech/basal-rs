//! Model loading, prompt and calibration options shared by the CLI and per-model YAML.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use basal_core::calibration::{snapshot_identity, CalibrationSource, ServedIdentity, VarLoopExit, VarLoopSettings};
use basal_core::engine::AutoOrderSettings;
use basal_core::manifest::ModelLoadOptions;
use basal_core::overflow::{ContextOverflow, OverflowSettings};
use basal_core::prompt::PromptLayout;
use basal_core::ModelManifest;
use clap::Args;
use serde::Deserialize;
use serde_json::{json, Value};

const EDGE_DEVICES: [&str; 5] = ["auto", "cpu", "cuda", "metal", "vulkan"];
const EDGE_MAX_PROMPT: usize = 8192;

#[derive(Args, Clone, Default, Deserialize)]
pub(crate) struct ModelOptions {
    /// Omni 2.0 Nano/Mini GGUF (edge) or Mini W8A16 with host tables (int8)
    #[arg(long, value_parser = ["edge", "int8"])]
    #[serde(default)]
    pub mode: Option<String>,
    /// Local GGUF weights for --mode edge (the base model supplies metadata)
    #[arg(long)]
    #[serde(default)]
    pub gguf: Option<PathBuf>,
    /// Edge backend (default auto)
    #[arg(long, value_parser = EDGE_DEVICES)]
    #[serde(default)]
    pub edge_device: Option<String>,
    /// Edge CPU threads (default 0 lets the library choose)
    #[arg(long)]
    #[serde(default)]
    pub edge_threads: Option<usize>,
    /// Edge GPU budget in MiB (default 0 sets no additional limit)
    #[arg(long)]
    #[serde(default)]
    pub edge_gpu_mb: Option<u64>,
    /// Total tokens per Edge call (default 8192, each prompt also limited to 8192)
    #[arg(long)]
    #[serde(default)]
    pub edge_batch_tokens: Option<usize>,
    /// Keep Omni 2.0 Nano/Mini tables on the host (automatic with the Omni BF16 profile and required for int8)
    #[arg(long, value_parser = ["off", "on", "auto"])]
    #[serde(default)]
    pub table_offload: Option<String>,
    /// Resolved from model and device capabilities before loading the manifest.
    #[arg(skip)]
    #[serde(skip)]
    pub(crate) omni_document: bool,
    /// Two-way Gemma on one CUDA or Metal GPU: keep the first N layers' MLP or expert weights and
    /// the per-layer token embedding (if present) in host RAM. Transfers on each forward.
    #[arg(long)]
    #[serde(default)]
    pub gemma_host_layers: Option<usize>,
    /// Cortex core passes (1..=4, bounded by the checkpoint's max_passes)
    #[arg(long)]
    #[serde(default)]
    varloop_passes: Option<u64>,
    /// Cortex pre-coda exit threshold (0..=1 or off, otherwise the checkpoint default)
    #[arg(long, value_name = "TAU|off")]
    #[serde(default, deserialize_with = "varloop_exit")]
    varloop_exit_tau: Option<VarLoopExit>,
    /// Cortex pre-coda LoopCD strength relative to pass one (finite, nonnegative, default 0)
    #[arg(long)]
    #[serde(default)]
    varloop_contrast_omega: Option<f64>,
    /// Opt in to trained exits: off (head-capable full depth) or a policy from thresholds.json
    #[arg(long)]
    #[serde(default)]
    pub early_exit: Option<String>,
    /// Local directory with published heads.pt and thresholds.json (alone defaults to off)
    #[arg(long)]
    #[serde(default)]
    pub exit_heads: Option<PathBuf>,
    /// Native second-checkpoint reasoning: off (default) or auto; only the published 2.0 4.5B pair
    #[arg(long, value_parser = ["off", "auto"])]
    #[serde(default)]
    pub think: Option<String>,
    /// Thinking arithmetic: inherit (default) or opt-in CUDA BF16 pointwise profile; no parity guarantee
    #[arg(long, value_parser = ["inherit", "upstream-bf16-pointwise"])]
    #[serde(default)]
    pub think_numerics: Option<String>,
    /// Most generated thinking tokens (default 256)
    #[arg(long)]
    #[serde(default)]
    pub think_tokens: Option<usize>,
    /// Thinking context cap, also bounded by the checkpoint context (default 8192)
    #[arg(long)]
    #[serde(default)]
    pub think_max_len: Option<usize>,
    /// Independent canonical/order1 calibration: PATH, off, or automatic root CALIBRATION.think.json
    #[arg(long)]
    #[serde(default)]
    pub think_calibration: Option<PathBuf>,
    /// Prompt layout (otherwise the model declaration, default canonical)
    #[arg(long, value_parser = ["canonical", "qfirst", "state_twice"])]
    #[serde(default)]
    pub layout: Option<String>,
    /// Explicit calibration file; otherwise select the model's layout/order calibration automatically
    #[arg(long, conflicts_with = "no_calibration")]
    #[serde(default)]
    pub calibration: Option<PathBuf>,
    /// Disable calibration, including automatic calibration files
    #[arg(long, conflicts_with = "calibration")]
    #[serde(default)]
    pub no_calibration: bool,
    /// Refuse mismatched calibration (otherwise keep temperatures and discard unverified limits)
    #[arg(long)]
    #[serde(default)]
    pub strict_calibration: bool,
    /// Adaptive orders: second pass when top probability is below this threshold (default 0.6)
    #[arg(long)]
    #[serde(default)]
    pub auto_tau: Option<f64>,
    /// Adaptive noul orders: inclusive uncertainty band (default 0.2 0.8)
    #[arg(long, num_args = 2, value_names = ["LO", "HI"])]
    #[serde(default)]
    pub auto_band: Option<Vec<f64>>,
    /// Long text context: refuse (default), or drop the state's middle before inference
    #[arg(long, value_parser = ["refuse", "truncate"])]
    #[serde(default)]
    pub context_overflow: Option<String>,
    /// Fraction of retained state tokens taken from its start, finite in `[0,1]` (default 1/3)
    #[arg(long)]
    #[serde(default)]
    pub truncate_head: Option<f64>,
}

// YAML model options are flattened. Accept numeric scalars as well as the CLI spelling.
fn varloop_exit<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Option<VarLoopExit>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Input {
        Number(f64),
        Text(String),
    }
    Option::<Input>::deserialize(d)?
        .map(|value| match value {
            Input::Number(tau) => Ok(VarLoopExit::Threshold(tau)),
            Input::Text(text) => text.parse().map_err(serde::de::Error::custom),
        })
        .transpose()
}

impl ModelOptions {
    pub(crate) fn varloop(&self) -> VarLoopSettings {
        VarLoopSettings {
            passes: self.varloop_passes,
            exit_tau: self.varloop_exit_tau,
            contrast_omega: self.varloop_contrast_omega,
        }
    }

    pub(crate) fn is_edge(&self) -> bool {
        self.mode.as_deref() == Some("edge")
    }

    pub(crate) fn is_w8a16(&self) -> bool {
        self.mode.as_deref() == Some("int8")
    }

    /// The Omni profile uses BF16 reductions even on GPUs where Nano otherwise defaults to FP16.
    pub(crate) fn effective_dtype<'a>(&self, dtype: &'a str) -> &'a str {
        if self.omni_document && dtype == "auto" {
            "bf16"
        } else {
            dtype
        }
    }

    pub(crate) fn wants_tables(&self) -> bool {
        match self.table_offload.as_deref() {
            None => self.is_w8a16(),
            Some(mode) => matches!(mode, "on" | "auto"),
        }
    }

    /// Mini Preview has the same dimensions as Mini, so require the canonical name too.
    pub(crate) fn omni_shape(&self, name: &str) -> Result<(usize, usize)> {
        match name {
            "basal-omni-2.0-mini" => Ok((2560, 42)),
            "basal-omni-2.0-nano" if !self.is_w8a16() => Ok((1536, 35)),
            _ if self.is_w8a16() => anyhow::bail!("--mode int8 requires Omni 2.0 Mini"),
            _ => anyhow::bail!("Edge and table offload require Omni 2.0 Nano or Mini (excluding Preview)"),
        }
    }

    fn has_edge_options(&self) -> bool {
        self.gguf.is_some()
            || self.edge_device.is_some()
            || self.edge_threads.is_some()
            || self.edge_gpu_mb.is_some()
            || self.edge_batch_tokens.is_some()
    }

    pub(crate) fn has_think_options(&self) -> bool {
        self.think_numerics.is_some()
            || self.think_tokens.is_some()
            || self.think_max_len.is_some()
            || self.think_calibration.is_some()
    }

    pub(crate) fn check_host_layers(
        &self,
        config: &basal_core::architecture::Architecture,
        two_way: bool,
    ) -> Result<()> {
        if let Some(layers) = self.gemma_host_layers.filter(|&n| n > 0) {
            ensure!(
                matches!(config, basal_core::architecture::Architecture::Gemma4(_))
                    && two_way
                    && layers <= config.num_layers(),
                "gemma_host_layers needs a two-way Gemma checkpoint and cannot exceed its layer count"
            );
        }
        Ok(())
    }

    pub(crate) fn is_set(&self) -> bool {
        self.mode.is_some()
            || self.has_edge_options()
            || self.table_offload.is_some()
            || self.gemma_host_layers.is_some()
            || self.exits_enabled()
            || self.varloop() != VarLoopSettings::default()
            || self.think.is_some()
            || self.has_think_options()
            || self.layout.is_some()
            || self.calibration.is_some()
            || self.no_calibration
            || self.strict_calibration
            || self.auto_tau.is_some()
            || self.auto_band.is_some()
            || self.context_overflow.is_some()
            || self.truncate_head.is_some()
    }
    /// Explicit shared CLI values override per-model YAML; one calibration source replaces the other.
    pub(crate) fn apply_cli(&mut self, cli: &Self) {
        if cli.mode.is_some() {
            self.mode.clone_from(&cli.mode);
        }
        if cli.gguf.is_some() {
            self.gguf.clone_from(&cli.gguf);
        }
        if cli.edge_device.is_some() {
            self.edge_device.clone_from(&cli.edge_device);
        }
        self.edge_threads = cli.edge_threads.or(self.edge_threads);
        self.edge_gpu_mb = cli.edge_gpu_mb.or(self.edge_gpu_mb);
        self.edge_batch_tokens = cli.edge_batch_tokens.or(self.edge_batch_tokens);
        if cli.table_offload.is_some() {
            self.table_offload.clone_from(&cli.table_offload);
        }
        if cli.gemma_host_layers.is_some() {
            self.gemma_host_layers = cli.gemma_host_layers;
        }
        self.varloop_passes = cli.varloop_passes.or(self.varloop_passes);
        self.varloop_exit_tau = cli.varloop_exit_tau.or(self.varloop_exit_tau);
        self.varloop_contrast_omega = cli.varloop_contrast_omega.or(self.varloop_contrast_omega);
        if cli.early_exit.is_some() {
            self.early_exit.clone_from(&cli.early_exit);
        }
        if cli.exit_heads.is_some() {
            self.exit_heads.clone_from(&cli.exit_heads);
        }
        if cli.think.is_some() {
            self.think.clone_from(&cli.think);
        }
        if cli.think_numerics.is_some() {
            self.think_numerics.clone_from(&cli.think_numerics);
        }
        if cli.think_tokens.is_some() {
            self.think_tokens = cli.think_tokens;
        }
        if cli.think_max_len.is_some() {
            self.think_max_len = cli.think_max_len;
        }
        if cli.think_calibration.is_some() {
            self.think_calibration.clone_from(&cli.think_calibration);
        }
        if cli.layout.is_some() {
            self.layout.clone_from(&cli.layout);
        }
        if cli.calibration.is_some() || cli.no_calibration {
            self.calibration.clone_from(&cli.calibration);
            self.no_calibration = cli.no_calibration;
        }
        self.strict_calibration |= cli.strict_calibration;
        if cli.auto_tau.is_some() {
            self.auto_tau = cli.auto_tau;
        }
        if cli.auto_band.is_some() {
            self.auto_band.clone_from(&cli.auto_band);
        }
        if cli.context_overflow.is_some() {
            self.context_overflow.clone_from(&cli.context_overflow);
        }
        if cli.truncate_head.is_some() {
            self.truncate_head = cli.truncate_head;
        }
    }

    pub(crate) fn overflow(&self) -> Result<OverflowSettings> {
        let policy = match self.context_overflow.as_deref().unwrap_or("refuse") {
            "refuse" => ContextOverflow::Refuse,
            "truncate" => ContextOverflow::Truncate,
            other => anyhow::bail!("unknown context_overflow {other:?} (refuse, truncate)"),
        };
        Ok(OverflowSettings::new(policy, self.truncate_head.unwrap_or(1.0 / 3.0))?)
    }

    pub(crate) fn auto_orders(&self) -> Result<AutoOrderSettings> {
        let band = match self.auto_band.as_deref() {
            None => [0.2, 0.8],
            Some([lo, hi]) => [*lo, *hi],
            Some(_) => anyhow::bail!("auto_band requires exactly two numbers"),
        };
        Ok(AutoOrderSettings::new(self.auto_tau.unwrap_or(0.6), band)?)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(self.mode.is_none() || self.is_edge() || self.is_w8a16(), "mode must be edge or int8");
        ensure!(
            matches!(self.table_offload.as_deref(), None | Some("off" | "on" | "auto")),
            "table_offload must be off, on or auto"
        );
        if self.is_edge() {
            ensure!(self.gguf.is_some(), "--mode edge requires --gguf");
            ensure!(!self.wants_tables(), "--mode edge conflicts with table_offload");
            if let Some(device) = self.edge_device.as_deref() {
                ensure!(EDGE_DEVICES.contains(&device), "unknown edge_device {device:?}");
            }
            ensure!(self.edge_batch_tokens != Some(0), "edge_batch_tokens must be positive");
        } else {
            ensure!(!self.has_edge_options(), "--gguf and --edge-* options require --mode edge");
        }
        ensure!(
            !self.omni_document || self.table_offload.as_deref() == Some("on"),
            "the Omni BF16 profile requires active host tables"
        );
        ensure!(!self.is_w8a16() || self.wants_tables(), "--mode int8 conflicts with --table-offload off");
        let thinking = self.thinking_enabled()?;
        if self.is_edge() || self.wants_tables() {
            ensure!(self.gemma_host_layers.unwrap_or(0) == 0, "Edge and table offload conflict with gemma_host_layers");
            ensure!(
                self.varloop() == VarLoopSettings::default(),
                "VarLoop requires Cortex and cannot be used with Edge GGUF or table offload"
            );
            ensure!(
                !self.exits_enabled() && !thinking && !self.has_think_options(),
                "Edge and table offload do not support trained exits or thinking"
            );
        }
        ensure!(
            !self.exits_enabled() || !thinking,
            "trained exits cannot be combined with the distinct thinking checkpoint"
        );
        self.think_numerics()?;
        self.think_settings()?;
        ensure!(!(self.no_calibration && self.calibration.is_some()), "calibration conflicts with no_calibration");
        if let Some(layout) = &self.layout {
            PromptLayout::parse(layout)?;
        }
        self.varloop().validate()?;
        self.auto_orders()?;
        self.overflow()?;
        Ok(())
    }

    pub(crate) fn thinking_enabled(&self) -> Result<bool> {
        match self.think.as_deref().unwrap_or("off") {
            "off" => Ok(false),
            "auto" => Ok(true),
            other => anyhow::bail!("unknown think {other:?} (off, auto)"),
        }
    }

    pub(crate) fn exits_enabled(&self) -> bool {
        self.early_exit.is_some() || self.exit_heads.is_some()
    }

    pub(crate) fn think_numerics(&self) -> Result<ThinkNumerics> {
        use basal_gpu::PlanError;
        if self.think_numerics.is_some() && !self.thinking_enabled()? {
            return Err(PlanError::Option("think_numerics requires think: auto (also for inherit)".into()).into());
        }
        match self.think_numerics.as_deref().unwrap_or("inherit") {
            "inherit" => Ok(ThinkNumerics::Inherit),
            "upstream-bf16-pointwise" => Ok(ThinkNumerics::UpstreamBf16Pointwise),
            other => {
                Err(PlanError::Option(format!("unknown think_numerics {other:?} (inherit, upstream-bf16-pointwise)"))
                    .into())
            }
        }
    }

    /// Refuse unsupported execution settings before reading checkpoint weights (including their digests).
    pub(crate) fn check_think_execution(
        &self,
        kernels: basal_gpu::Kernels,
        quantization: basal_gpu::Quantization,
        mode: basal_gpu::InferenceMode,
        split: bool,
        reproducibility: basal_gpu::Reproducibility,
    ) -> Result<()> {
        if self.think_numerics()? == ThinkNumerics::Inherit {
            return Ok(());
        }
        use basal_gpu::{DiagnosticOverrides, InferenceMode, Kernels, PlanError, Quantization, Reproducibility};
        if basal_gpu::plan::BackendKind::llama() != basal_gpu::plan::BackendKind::Cuda
            || kernels != Kernels::Fused
            || quantization != Quantization::None
            || mode == InferenceMode::Balanced
            || split
            || reproducibility == Reproducibility::Pinned
            || DiagnosticOverrides::process().norm() == Some("register")
            || DiagnosticOverrides::process().gemm() == Some("cublas")
        {
            return Err(PlanError::Option("upstream-bf16-pointwise requires single-device CUDA Llama, fused dense kernels, adaptive GEMM, no balanced mode, BASAL_NORM=register or BASAL_GEMM=cublas".into()).into());
        }
        Ok(())
    }

    pub(crate) fn load_exits(&self, manifest: &ModelManifest) -> Result<Option<basal_core::early_exit::ExitArtifacts>> {
        if !self.exits_enabled() {
            return Ok(None);
        }
        Ok(Some(basal_core::early_exit::ExitArtifacts::load(
            manifest,
            self.exit_heads.as_deref(),
            self.early_exit.as_deref().unwrap_or("off"),
        )?))
    }

    fn think_settings(&self) -> Result<basal_core::thinking::ThinkSettings> {
        basal_core::thinking::ThinkSettings::new(self.think_tokens.unwrap_or(256), self.think_max_len.unwrap_or(8192))
    }

    /// Validate the separately published checkpoint, tokenizer, calibration and content identities before GPU or
    /// GEMM activity. No fallback to base weights, adapters or an untrained smaller model.
    pub(crate) fn load_thinking(&self, base: &ModelManifest) -> Result<Option<LoadedThinking>> {
        let numerics = self.think_numerics()?;
        if !self.thinking_enabled()? {
            return Ok(None);
        }
        use basal_core::prompt::{ChatStyle, PromptFormat};
        use basal_core::thinking::{THINK_REPO, THINK_REVISION};
        ensure!(
            base.name == "basal-2.0-4.5B"
                && base.chat_style == ChatStyle::Llama
                && base.prompt_format == PromptFormat::Two,
            "native thinking supports only {THINK_REPO}@{THINK_REVISION} with its separate think/ checkpoint"
        );
        let dir = base.dir.join("think");
        let automatic = base.dir.join("CALIBRATION.think.json");
        let source = match self.think_calibration.as_deref() {
            Some(p) if p == Path::new("off") => CalibrationSource::Off,
            Some(p) => CalibrationSource::File(p),
            None if automatic.is_file() => CalibrationSource::File(&automatic),
            None => CalibrationSource::Off,
        };
        let calibration_label = match source {
            CalibrationSource::File(p) => {
                p.file_name().context("thinking calibration filename")?.to_string_lossy().into_owned()
            }
            _ if self.think_calibration.is_some() => "off".into(),
            _ => {
                crate::warn!("thinking: root CALIBRATION.think.json missing; using T=1");
                "missing".into()
            }
        };
        let manifest = ModelManifest::load_thinking(&dir, source)?;
        ensure!(manifest.calibration_unvalidated.is_none(), "thinking calibration must fit canonical/order1");
        let settings = self.think_settings()?;
        basal_core::thinking::ThinkSettings::new(
            settings.tokens,
            settings.max_len.min(manifest.config.max_positions()),
        )?;
        // Config and tokenizer identity is checked before the expensive weight digests and before any load.
        let mut sources = json!({"repo":THINK_REPO,"revision":THINK_REVISION,"checkpoint":"think/","files":{}});
        for name in crate::config::MODEL_METADATA {
            let base_bytes = std::fs::read(base.dir.join(name)).with_context(|| format!("reading base {name}"))?;
            let think_bytes = std::fs::read(dir.join(name)).with_context(|| format!("reading think {name}"))?;
            if name == "tokenizer.json" {
                ensure!(
                    content_hash(&think_bytes) == "20f059c5ba108cc6e4d59df55be30e73c30b86ff7aab314362bfa4eff1e21657",
                    "thinking requires the published tokenizer content identity"
                );
            }
            if matches!(name, "tokenizer.json" | "tokenizer_config.json" | "chat_template.jinja") {
                ensure!(base_bytes == think_bytes, "base/think {name} differs from the published compatible pair");
            }
            sources["files"][format!("base/{name}")] = content_hash(&base_bytes).into();
            sources["files"][format!("think/{name}")] = content_hash(&think_bytes).into();
        }
        let (basal_core::architecture::Architecture::Llama(b), basal_core::architecture::Architecture::Llama(t)) =
            (&base.config, &manifest.config)
        else {
            anyhow::bail!("thinking needs two Llama checkpoints");
        };
        ensure!(
            b.num_layers == t.num_layers
                && b.hidden == t.hidden
                && b.vocab == t.vocab
                && b.heads == t.heads
                && b.kv_heads == t.kv_heads
                && b.head_dim == t.head_dim
                && b.intermediate == t.intermediate
                && b.bias == t.bias
                && b.rms_eps == t.rms_eps
                && b.rope_theta == t.rope_theta
                && b.max_positions == t.max_positions,
            "base/think architecture mismatch"
        );
        ensure!(
            t.num_layers == 60
                && t.hidden == 2048
                && t.intermediate == 11008
                && t.heads == 16
                && t.kv_heads == 2
                && t.head_dim == 128
                && t.vocab == 32000
                && t.rms_eps == 1e-6
                && t.rope_theta == 1_000_000.0
                && t.max_positions == 32768
                && t.bias,
            "thinking requires the published 4.5B architecture"
        );
        let tokenizer = basal_core::tokenize::BasalTokenizer::load(&dir.join("tokenizer.json"))?;
        ensure!(tokenizer.vocab_size() == t.vocab, "thinking vocabulary size differs from config");
        let raw: Value = serde_json::from_slice(&std::fs::read(dir.join("tokenizer.json"))?)?;
        let decoder = json!({"type":"Sequence","decoders":[
            {"type":"Replace","pattern":{"String":"▁"},"content":" "},
            {"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]});
        ensure!(
            raw.get("decoder") == Some(&decoder),
            "thinking decoded-byte bound requires the published Llama decoder"
        );
        let generation_bytes =
            std::fs::read(dir.join("generation_config.json")).context("thinking generation_config.json")?;
        let generation: Value = serde_json::from_slice(&generation_bytes)?;
        let eos: Vec<u32> = generation["eos_token_id"]
            .as_array()
            .context("thinking EOS must be a list")?
            .iter()
            .map(|v| v.as_u64().and_then(|x| u32::try_from(x).ok()).context("invalid thinking EOS ID"))
            .collect::<Result<_>>()?;
        ensure!(!eos.is_empty() && eos.iter().all(|v| (*v as usize) < t.vocab), "invalid thinking EOS vocabulary");
        ensure!(
            eos.len() == 2 && eos.contains(&4) && eos.contains(&2),
            "thinking requires the published effective EOS set [4, 2]"
        );
        sources["files"]["think/generation_config.json"] = content_hash(&generation_bytes).into();
        // These digests bind the supported full checkpoint pair even when supplied through local directories.
        // Shards/alternate checkpoints require a separately qualified identity, rather than matching shape alone.
        for (checkpoint, expected) in [
            (base.dir.as_path(), "481d8ea4972379a611f46784196e407bee239a37c3981c6e29ff1aaaeb0f19c2"),
            (dir.as_path(), "1e295ab2bcc6e812bc9e22f710cd0a6fc4d91371eefffcb271d77cb6ad97c8a5"),
        ] {
            let hash = file_hash(&checkpoint.join("model.safetensors"))?;
            ensure!(hash == expected, "native thinking requires the exact published base/think weight identities");
            let key = if checkpoint == base.dir { "base/model.safetensors" } else { "think/model.safetensors" };
            sources["files"][key] = hash.into();
        }
        Ok(Some(LoadedThinking { manifest, settings, eos, calibration_label, sources, numerics }))
    }

    /// Identity follows upstream: HF snapshot repo/commit, otherwise the actual configured source and no revision.
    /// Never infer identity from the routed name or basal.json. Runs after model-file resolution, before GEMM
    /// selection and GPU weight loading.
    pub(crate) fn load_manifest(&self, dir: &Path, orders: Option<&str>, source: &str) -> Result<ModelManifest> {
        self.validate()?;
        let snapshot = snapshot_identity(dir);
        let identity = match &snapshot {
            Some((repo, revision)) => ServedIdentity { model: repo, revision: Some(revision) },
            None => ServedIdentity { model: source, revision: None },
        };
        let mut manifest = ModelManifest::load_with_varloop(
            dir,
            ModelLoadOptions {
                orders,
                layout: self.layout.as_deref().map(PromptLayout::parse).transpose()?,
                calibration: if self.no_calibration {
                    CalibrationSource::Off
                } else if let Some(path) = &self.calibration {
                    CalibrationSource::File(path)
                } else {
                    CalibrationSource::Automatic
                },
                strict_calibration: self.strict_calibration,
                row_fp8: crate::row_fp8(),
                fused_u1: crate::fused_u1(),
                gemma_host_layers: self.gemma_host_layers.unwrap_or(0),
                edge_gguf: self.gguf.as_deref(),
                int8_w8a16: self.is_w8a16(),
                served_identity: Some(identity),
            },
            self.varloop(),
        )
        .context("loading model prompt and calibration settings")?;
        if self.is_edge() || self.wants_tables() {
            let basal_core::architecture::Architecture::Gemma4(cfg) = &mut manifest.config else {
                anyhow::bail!("Edge and table offload require Gemma 4");
            };
            ensure!(
                self.omni_shape(&manifest.name)? == (cfg.hidden, cfg.layers.len())
                    && manifest.two_way.is_some()
                    && !cfg.unified
                    && !cfg.text_only
                    && cfg.moe.is_none(),
                "expected the two-way Omni 2.0 Nano or Mini base model metadata"
            );
            if self.is_edge() {
                let batch_tokens = self.edge_batch_tokens.unwrap_or(EDGE_MAX_PROMPT);
                cfg.max_positions = cfg.max_positions.min(EDGE_MAX_PROMPT).min(batch_tokens);
                // Keep the effective window valid even for a batch smaller than the checkpoint's window.
                cfg.sliding_window = cfg.sliding_window.min(cfg.max_positions);
            }
        }
        self.check_host_layers(&manifest.config, manifest.two_way.is_some())?;
        if crate::row_fp8() || crate::fused_u1() {
            ensure!(
                cfg!(feature = "cuda")
                    && manifest.two_way.is_some()
                    && matches!(&manifest.config, basal_core::architecture::Architecture::Gemma4(cfg) if cfg.text_only),
                "native row FP8 and fused U1 require Cortex on CUDA"
            );
        }
        // Local log: unlike the metadata, it may name the fitted and served identities.
        let provenance = &manifest.calibration_provenance;
        if let Some(warning) = &manifest.calibration_unvalidated {
            crate::warn!("{}: {warning}", manifest.name);
        }
        if let Some(identity) = &provenance.identity_warning {
            crate::warn!("{}: explicit calibration {identity}; only temperatures retained", manifest.name);
        }
        if !provenance.explicit && !provenance.off && provenance.content_sha256.is_none() {
            crate::warn!("{}: no calibration file; probabilities are uncalibrated", manifest.name);
        }
        Ok(manifest)
    }
}

#[derive(Clone)]
pub(crate) struct LoadedThinking {
    pub manifest: ModelManifest,
    pub settings: basal_core::thinking::ThinkSettings,
    pub eos: Vec<u32>,
    pub calibration_label: String,
    pub sources: Value,
    pub numerics: ThinkNumerics,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThinkNumerics {
    Inherit,
    UpstreamBf16Pointwise,
}

fn content_hash(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

/// Keep GPU models, stage order, overrides, GEMM table digest and fallback, but omit replica-local ordinals.
/// Only the digest reaches public metadata, never raw environment overrides.
pub(crate) fn execution_plan_sha256(mut identity: Value) -> Result<String> {
    let gpus = identity.get_mut("gpus").and_then(Value::as_array_mut).context("execution plan without GPU stages")?;
    for gpu in gpus {
        gpu.as_object_mut().context("invalid execution plan GPU stage")?.remove("device");
    }
    Ok(content_hash(&serde_json::to_vec(&identity)?))
}

pub(crate) fn plan_identity(manifest: &ModelManifest, plan: &basal_gpu::ResolvedExecutionPlan) -> Value {
    let mut identity = plan.identity();
    if manifest.is_int8_w8a16() {
        identity["quantization"] = json!("int8_w8a16");
    }
    identity
}

pub(crate) fn bind_execution_plan(manifest: &mut ModelManifest, plan: &basal_gpu::ResolvedExecutionPlan) -> Result<()> {
    manifest.execution_plan_sha256 = Some(execution_plan_sha256(plan_identity(manifest, plan))?);
    Ok(())
}

pub(crate) fn bind_edge_plan(manifest: &mut ModelManifest, backend: &Value) -> Result<()> {
    // Includes the full GGUF digest and resolved numerics, never the path or load duration.
    let mut plan = json!({"abi": 1, "execution": backend});
    for name in crate::config::MODEL_METADATA {
        plan[name] = file_hash(&manifest.dir.join(name))?.into();
    }
    manifest.execution_plan_sha256 = Some(content_hash(&serde_json::to_vec(&plan)?));
    Ok(())
}

fn file_hash(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut h = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        h.update(&buffer[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

/// Effective prompt, calibration and adaptive-order settings that change results (batch fingerprints, benchmark
/// reports). The same file can supply temperatures alone or also certified limits. Record that distinction
/// and the exact content hash, without any path or model identifier.
pub(crate) fn record_effective_settings(
    target: &mut Value,
    manifest: &ModelManifest,
    auto: AutoOrderSettings,
    overflow: OverflowSettings,
) {
    let calibration = &manifest.calibration_provenance;
    target["orders"] = manifest.orders.metadata();
    target["layout"] = manifest.layout.as_str().into();
    target["calibration"] = json!({
        "content_sha256": calibration.content_sha256,
        "off": calibration.off,
        "strict": calibration.strict,
        "validated": calibration.content_sha256.is_some() && manifest.calibration_unvalidated.is_none(),
    });
    target["auto_orders"] = json!(auto);
    target["context_overflow"] = overflow.policy().as_str().into();
    target["truncate_head"] = overflow.head_share().into();
}

/// API metadata warning without local source identities or the calibration's full path.
pub(crate) fn calibration_warning(manifest: &ModelManifest) -> Option<String> {
    let mut warnings = Vec::new();
    if let Some(warning) = &manifest.calibration_unvalidated {
        warnings.push(warning.as_str());
    }
    if manifest.calibration_provenance.identity_warning.is_some() {
        warnings.push("explicit calibration was fitted on another model or revision; only temperatures retained");
    }
    (!warnings.is_empty()).then(|| warnings.join("; "))
}
