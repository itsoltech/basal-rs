//! Optional Basal endpoints and the exact serving signature shared by fitters, logs and inference.
use super::{
    chat, json, response_cache, App, Arc, Backend, Engine, IntoResponse, Json, Response, ServeOptions, State,
    StatusCode, Value,
};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(clap::Args, Debug)]
pub(crate) struct Options {
    #[command(flatten)]
    chat: chat::Options,
    #[command(flatten)]
    navigation: crate::mcp::NavigationArgs,
    /// Maximum total candidates across all rank questions in a native request
    #[arg(long,default_value_t=basal_core::rank::MAX_CANDIDATES)]
    rank_max_candidates: usize,
    /// Reconsider low-confidence format-2 decisions at this threshold
    #[arg(long)]
    reread: Option<f64>,
    /// Combine the two readouts or keep only the second
    #[arg(long, default_value="mean", value_parser=["mean", "second"])]
    reread_combine: String,
    /// Token budget per second prompt
    #[arg(long, default_value_t = 2048)]
    reread_max_tokens: usize,
    /// Image token budget on a second read (requires --media)
    #[arg(long)]
    reread_image: Option<usize>,
    /// Bind fitted decision rules to the single served model
    #[arg(long)]
    decision_rules: Option<PathBuf>,
    /// Include the original request in the decision log (may contain personal data)
    #[arg(long)]
    log_requests: bool,
    /// Keep a sample of /v1/basal text requests for migration replay (may contain personal data)
    #[arg(long, conflicts_with_all = ["log_requests", "response_cache_mb"])]
    log_request_sample: Option<f64>,
    /// Probability of selecting a request for review
    #[arg(long)]
    review_sample: Option<f64>,
    /// Secret file used for deterministic review sampling
    #[arg(long)]
    review_secret: Option<PathBuf>,
    /// Budget in MiB for per-credential cached HTTP responses
    #[arg(long)]
    response_cache_mb: Option<f64>,
    /// Response cache lifetime in seconds (default 600)
    #[arg(long)]
    response_cache_ttl: Option<f64>,
}

#[derive(Clone, Copy)]
pub(super) enum RequestLog {
    Omit,
    All,
    Migration(f64),
}

pub(crate) struct Features {
    pub(super) chat: Option<chat::Chat>,
    pub(super) navigation: Option<crate::mcp::Navigation>,
    pub(super) rank_max_candidates: usize,
    pub(crate) decision_rules: Option<PathBuf>,
    pub(crate) reread: Option<basal_core::reread::Settings>,
    pub(super) log_requests: RequestLog,
    pub(super) review_sample: Option<f64>,
    pub(super) review_secret: Option<PathBuf>,
    pub(super) cache: Option<response_cache::ResponseCache>,
}

impl Features {
    pub(crate) fn check_recheck(&self) -> Result<()> {
        ensure!(self.cache.is_none(), "recheck cannot be combined with a response cache");
        ensure!(
            self.reread.is_none() && self.decision_rules.is_none(),
            "recheck cannot be combined with reread or decision rules"
        );
        Ok(())
    }
}

impl Default for Features {
    fn default() -> Self {
        Self {
            chat: None,
            navigation: None,
            rank_max_candidates: basal_core::rank::MAX_CANDIDATES,
            decision_rules: None,
            reread: None,
            log_requests: RequestLog::Omit,
            review_sample: None,
            review_secret: None,
            cache: None,
        }
    }
}
impl Options {
    pub(crate) fn build(self, log: Option<&Path>, mcp: crate::mcp::Switch, models: usize) -> Result<Features> {
        ensure!(
            (1..=basal_core::rank::MAX_CANDIDATES).contains(&self.rank_max_candidates),
            "--rank-max-candidates must be in 1..=10000"
        );
        ensure!(self.decision_rules.is_none() || models == 1, "--decision-rules requires a single model");
        ensure!(!self.log_requests || log.is_some(), "--log-requests needs --log-decisions");
        let log_requests = if let Some(p) = self.log_request_sample {
            ensure!(log.is_some(), "--log-request-sample needs --log-decisions");
            ensure!(p > 0.0 && p <= 1.0, "--log-request-sample must be in (0, 1]");
            RequestLog::Migration(p)
        } else if self.log_requests {
            RequestLog::All
        } else {
            RequestLog::Omit
        };
        ensure!(self.review_secret.is_none() || self.review_sample.is_some(), "--review-secret needs --review-sample");
        ensure!(
            self.review_sample.is_none() || self.response_cache_mb.is_none(),
            "--review-sample cannot be combined with a response cache"
        );
        let navigation = self.navigation.load()?;
        ensure!(navigation.is_none() || matches!(mcp, crate::mcp::Switch::On), "--mcp-tree requires --mcp on");
        Ok(Features {
            chat: self.chat.build()?,
            navigation,
            rank_max_candidates: self.rank_max_candidates,
            decision_rules: self.decision_rules,
            reread: basal_core::reread::Settings::new(
                self.reread,
                &self.reread_combine,
                self.reread_max_tokens,
                self.reread_image,
            )?,
            log_requests,
            review_sample: self.review_sample,
            review_secret: self.review_secret,
            cache: response_cache::ResponseCache::new(self.response_cache_mb, self.response_cache_ttl)?,
        })
    }
}

pub(crate) fn entry<B: Backend>(engine: &Engine<B>, long_tokens: usize) -> Result<Value> {
    let manifest = &engine.manifest;
    let mut entry = super::metadata_for_model(engine);
    let config = engine.backend.describe();
    let cache = engine.backend.cache_stats().unwrap_or_default();
    let edge = manifest.is_edge();
    let w8a16 = manifest.is_int8_w8a16();
    entry["engine_version"] = concat!("basal-rs/", env!("CARGO_PKG_VERSION")).into();
    entry["model_content"] = manifest.model_content_id()?.into();
    if edge || w8a16 || config["backend"] == "edge" || config["quantization"] == "int8_w8a16" {
        ensure!(
            manifest.matches_projection_mode(&config),
            "weight source or quantization differs from the loaded backend"
        );
    }
    entry["model_weights"] = if edge { Value::Null } else { entry["model_content"].clone() };
    entry["revision"] = basal_core::calibration::snapshot_identity(&manifest.dir).map(|(_, rev)| rev).into();
    entry["model_files"] = manifest.calibration_provenance.model_files.clone().into();
    entry["calibration_sha256"] = manifest.calibration_provenance.content_sha256.clone().into();
    entry["device"] = if edge { config["device"].clone() } else { config["backend"].clone() };
    entry["edge_threads"] = if edge { config["edge_threads"].clone() } else { Value::Null };
    entry["dtype"] = config.get("precision").unwrap_or(&config["activations"]).clone();
    entry["quant"] = config.get("quantization").unwrap_or(&config["weights"]).clone();
    if edge {
        // The model directory supplies the tokenizer. Only the external GGUF identifies the weights.
        entry["mode"] = "edge".into();
        entry["gguf"] = entry["model_content"].clone();
        entry["serving_numerics"] = json!({
            "gpu": null, "graph_memory_gb": null, "graph_shapes": null, "edge": config["edge"]
        });
    } else if w8a16 {
        // basal-calibrate --url selects CALIBRATION.int8_w8a16.json from the mode and resolved quant.
        entry["mode"] = "int8".into();
    }
    // The upstream fitter keeps attn and think in the signature and drops unknown top-level fields.
    let plan = manifest.execution_plan_sha256.as_deref().context("missing serving execution plan identity")?;
    entry["attn"] = json!({
        "kernel": config["attention_kernel"], "gemm": config["gemm"], "ops": config["kernels"],
        "readout": config["readout"], "fused": config["fused_rope"], "products": config["attention_products"],
        "execution_plan_sha256": plan,
    });
    if config["table_offload"] == true {
        entry["table_offload"] = true.into();
        // Dense offload only changes storage. Preserve the existing inference signature.
        if w8a16 {
            entry["attn"]["table_offload"] = true.into();
        }
    }
    if entry["think"].is_object() {
        let mut thinking = engine.thinking_profile();
        let identity = thinking.pointer_mut("/sources/execution_plan").context("missing thinking execution plan")?;
        entry["think"]["execution_plan_sha256"] = crate::model_options::execution_plan_sha256(identity.take())?.into();
    }
    entry["tree"] = json!({"tokens":engine.tree_max_tokens,"forward":engine.forward_max_tokens});
    entry["long_lane"] = long_tokens.into();
    entry["template_prefix"] = (cache.template_entries != 0).into();
    entry["prefix_cache"] = (cache.template_entries != 0 || cache.state_budget_bytes != 0).into();
    if cache.state_budget_bytes != 0 {
        entry["state_cache_bits"] = config.get("state_cache_bits").cloned().unwrap_or_else(|| 16.into());
        entry["state_cache_match"] = "prefix".into();
    }
    if entry["orders"] == "auto" {
        entry["orders_auto"] = json!(engine.auto_orders());
    }
    let buckets: serde_json::Map<_, _> = manifest
        .temperature_buckets
        .iter()
        .map(|(kind, buckets)| {
            let levels: serde_json::Map<_, _> =
                buckets.iter().map(|b| (format!("{}-{}", b.lo, b.hi), b.temperature.into())).collect();
            (kind.as_str().into(), Value::Object(levels))
        })
        .collect();
    entry["temperature_per_bucket"] = Value::Object(buckets);
    if manifest.calibration_unvalidated.is_none() {
        entry["certified"] = manifest.certified_table();
    }
    let overflow = engine.context_overflow();
    entry["context"] = json!({"limit":manifest.config.max_positions(),"overflow":overflow.policy().as_str(),"truncate_head":overflow.head_share()});
    entry["reread"] = engine.reread_profile();
    if config["gemma_fp8"] == "row" || config["u1_gemm"].is_string() {
        entry["quant"] = json!({"weights":entry["quant"],"fp8":config["gemma_fp8"],"u1_gemm":config["u1_gemm"]});
    }
    if config["varloop"].is_object() {
        let point = manifest.varloop.as_ref().context("missing VarLoop operating point")?;
        ensure!(
            manifest.matches_projection_mode(&config),
            "VarLoop projection mode or U1 host MLP layers differ from the loaded backend"
        );
        entry["varloop_passes"] = point.passes.into();
        entry["varloop_exit_tau"] = point.exit_tau.into();
        entry["varloop_contrast_omega"] = Value::Null;
        entry["varloop_options"] = point.options.clone();
    }
    if config["gemma_fp8"] == "row" {
        entry["fp8_scaling"] = "row".into();
        entry["fp8_bf16_layers"] = 2.into();
        entry["fp8_accum"] = "fast".into();
    }
    entry["decision_rules"] = manifest.decision_rules();
    Ok(entry)
}

pub(super) fn capabilities_for<B: Backend>(
    engine: &Engine<B>,
    entry: &Value,
    opts: &ServeOptions,
    supports_media: bool,
) -> Value {
    let manifest = &engine.manifest;
    let config = engine.backend.describe();
    let cache = engine.backend.cache_stats().unwrap_or_default();
    let mut endpoints = vec![
        "/v1/systemone",
        "/v1/basal",
        "/v1/decisions",
        super::gemini::PATH,
        "/v1/models",
        "/v1/capabilities",
        "/health",
    ];
    if opts.metrics {
        endpoints.push("/metrics");
    }
    if opts.api.chat.is_some() {
        endpoints.push("/v1/chat/completions");
    }
    if matches!(opts.mcp, crate::mcp::Switch::On) {
        endpoints.push("/mcp");
    }
    if opts.ui.is_some() {
        endpoints.push("/ui");
    }
    let media = entry.get("media").cloned().unwrap_or_else(|| json!([]));
    let has_media = media.as_array().is_some_and(|a| !a.is_empty());
    let disk = config["state_cache_disk_bytes"].as_u64().filter(|x| *x != 0).map(|d| json!({"budget_bytes":d}));
    let state_cache =
        (cache.state_budget_bytes != 0).then(|| json!({"budget_bytes":cache.state_budget_bytes,"disk":disk}));
    json!({
        "version":crate::upstream::VERSION,"engine_version":entry["engine_version"],"model":manifest.name,"mode":entry["mode"],"endpoints":endpoints,
        "question_types":["choice","noul","score","act","multi","tool","rank"],
        "decisions_question_types":["predicate","choice","score"],
        "gemini_decisions_question_types":["noul","choice","score"],
        "options":{"min":2,"max":manifest.prompt_format.max_options()},
        "request":{"lang":["pl","en"],"media":media,
            "detail":if has_media{vec!["default","high"]}else{vec![]},
            "early_exit":entry["early_exit"],"think":entry["think"].get("available").cloned().unwrap_or_else(||json!([])),
            "evidence":manifest.two_way.is_none() && engine.backend.has_evidence(),
            "coverage":manifest.coverage_levels(),"max_error":manifest.max_error_targets(),
            "trace":[false,true],"errors":["request","per_question"],
            "media_upload":if has_media{vec!["base64","multipart"]}else{vec![]}},
        "limits":{"max_branches":4096,"max_body_bytes":if supports_media{256<<20}else{2<<20},
            "max_prompt_bytes":32<<20,"max_requests":opts.max_inflight,"request_timeout_s":null,
            "rank_max_candidates":opts.api.rank_max_candidates,"context_tokens":manifest.config.max_positions(),
            "max_depth":127,"decisions_max_questions":super::openai::MAX_QUESTIONS,
            "gemini_decisions_max_questions":super::gemini::MAX_QUESTIONS,
            "response_cache":opts.api.cache.as_ref().map(response_cache::ResponseCache::metadata)},
        "state_cache":state_cache
    })
}

#[derive(Deserialize)]
pub(super) struct Query {
    model: Option<String>,
}

pub(super) async fn capabilities(
    State(app): State<Arc<App>>,
    axum::extract::Query(q): axum::extract::Query<Query>,
) -> Response {
    let name = q.model.as_ref().unwrap_or(&app.default_model);
    if let Some(policy) = app.routing.as_ref().and_then(|r| r.get(name)) {
        return Json(policy.capabilities(&app)).into_response();
    }
    match app.capabilities.get(name) {
        Some(caps) => Json(caps).into_response(),
        None => {
            super::error_response(StatusCode::UNPROCESSABLE_ENTITY, json!({"error":format!("Unknown model: {name}")}))
        }
    }
}
