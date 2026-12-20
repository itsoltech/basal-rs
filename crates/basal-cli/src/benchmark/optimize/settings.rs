//! Single changes relative to the measured serve defaults. Keep the requested model, orders and precision.

use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

use super::{GpuArgs, ModelArgs, OptimizeOptions, Options, Scenario, Schedule};
use crate::config::{model_ref, ModelConfig, ServeConfig};

#[derive(Clone)]
pub(super) struct Candidate {
    pub name: &'static str,
    pub gpu: GpuArgs,
    pub server: Options,
    pub batch_window_ms: Option<u64>,
}

impl Candidate {
    pub fn baseline(model: &ModelArgs, gpu: &GpuArgs, args: &OptimizeOptions, requests: usize) -> Result<Self> {
        ensure!(
            gpu.kernels == "fused" && gpu.readout == "f32" && !gpu.state_store.enabled(),
            "optimize: samodzielny YAML wymaga --kernels fused, --readout f32 i cache 16-bit bez katalogu"
        );
        gpu.model_options.validate()?;
        gpu.quantization(&model.model)?;
        let defaults = ServeConfig::for_models(Vec::new());
        let source = model_ref(&model.model)?;
        let concurrency = if args.concurrency.is_empty() {
            if requests == 1 {
                vec![1]
            } else {
                vec![1, requests.min(4)]
            }
        } else {
            args.concurrency.clone()
        };
        ensure!(
            concurrency.len() <= 8
                && concurrency.windows(2).all(|pair| pair[0] < pair[1])
                && concurrency.iter().all(|&n| n <= requests),
            "--concurrency: podaj do 8 rosnących poziomów, każdy co najwyżej równy liczbie żądań"
        );
        let server = Options {
            requests: None,
            scenario: Scenario::Mixed,
            concurrency,
            warmup: args.warmup,
            timeout_ms: args.timeout_ms,
            ram_reserve_gib: args.ram_reserve_gib,
            gpu_reserve_gib: args.gpu_reserve_gib,
            max_batch_tokens: source.max_batch_tokens,
            max_inflight: defaults.max_inflight,
            max_large_inflight: args.max_large_inflight,
            schedule: source.schedule,
            long_tokens: source.long_tokens,
            long_slice_ms: defaults.long_slice_ms,
            out: None,
            json: true,
        };
        server.validate()?;
        Ok(Self { name: "baseline", gpu: gpu.clone(), server, batch_window_ms: None })
    }

    pub fn alternatives(&self, measured: &Value, window: u64) -> Vec<Self> {
        let plan = &measured["execution_plan"];
        let concurrent = self.server.concurrency.iter().any(|&n| n > 1);
        let mut candidates = Vec::new();
        let mut add = |name: &'static str, change: fn(&mut Self)| {
            let mut candidate = self.clone();
            candidate.name = name;
            change(&mut candidate);
            candidates.push(candidate);
        };
        add("small_batch", |c| c.server.max_batch_tokens = 2048);
        add("large_batch", |c| c.server.max_batch_tokens = 16384);
        if concurrent {
            add("fifo", |c| c.server.schedule = Schedule::Fifo);
        }
        add("single_lane", |c| c.server.long_tokens = 0);
        if measured["settings"]["prefix_cache"] == true {
            add("no_prefix_cache", |c| c.gpu.no_prefix_cache = true);
        }
        if self.gpu.state_cache_mb > 0 {
            add("no_state_cache", |c| c.gpu.state_cache_mb = 0);
        }
        if plan["policy"]["family"] == "llama" && self.gpu.tree_max_tokens > 4096 {
            add("shorter_tree", |c| c.gpu.tree_max_tokens = 4096);
        }
        // The published Max and Expert Compact calibration is tied to their fused CUDA execution.
        let compact = measured["model"]["name"].as_str().and_then(crate::models::fused_compact).is_some();
        if cfg!(feature = "cuda")
            && self.gpu.inference_mode == "auto"
            && !compact
            && !self.gpu.model_options.omni_profile()
        {
            add("accurate_attention", |c| c.gpu.inference_mode = "accurate".into());
            if plan["policy"]["family"] == "llama"
                && plan["precision"] == "f16"
                && plan["policy"]["attention"] != "balanced_qk1"
                && self.gpu.model_options.think_numerics.is_none()
            {
                add("balanced_attention", |c| c.gpu.inference_mode = "balanced".into());
            }
        }
        // Never replace an explicitly selected GEMM artifact or relax a pinned plan.
        if self.gpu.gemm_table.is_none() && plan["gemm"]["table"].is_object() {
            add("runtime_gemm", |c| c.gpu.gemm_table = Some(PathBuf::from("none")));
        }
        let current = &measured["settings"]["effective_batch_window_ms"];
        if concurrent && current.as_u64() != Some(window) {
            candidates.push(Self { name: "batch_window", batch_window_ms: Some(window), ..self.clone() });
        }
        candidates
    }

    /// JSON scalars and arrays are legal YAML flow values. User strings (including paths and revisions)
    /// are always quoted. Reject an unrepresentable path instead of writing a lossy substitute.
    pub fn yaml(&self, source: &ModelConfig, name: &str) -> Result<String> {
        let g = &self.gpu;
        let s = &self.server;
        let m = &g.model_options;
        let gemm = g.gemm_table.as_deref().map_or(Some("auto"), |p| p.to_str()).context("--gemm-table: UTF-8")?;
        let fields = json!({
            "repo": source.repo, "revision": source.revision, "path": serde_json::to_value(&source.path)?,
            "device": g.device, "layer_split": g.layer_split.as_ref().map(|split| split.stages()),
            "dtype": g.dtype, "inference_mode": g.inference_mode, "quantization": g.quantization.as_deref().unwrap_or("none"),
            "gemm_table": gemm, "max_batch_tokens": s.max_batch_tokens, "batch_window_ms": self.batch_window_ms,
            "schedule": match s.schedule { Schedule::Fifo => "fifo", Schedule::Hrrn => "hrrn" },
            "long_tokens": s.long_tokens, "state_cache_mb": g.state_cache_mb, "tree_max_tokens": g.tree_max_tokens,
            "no_prefix_cache": g.no_prefix_cache, "orders": g.orders, "media": g.media,
            "mode": m.mode, "table_offload": m.table_offload, "omni_last_token": m.omni_last_token.then_some(true),
            "omni_long_token": m.omni_long_token.then_some(true), "omni_document": m.omni_document.then_some(true),
            "gemma_host_layers": m.gemma_host_layers, "early_exit": m.early_exit,
            "exit_heads": serde_json::to_value(&m.exit_heads)?, "think": m.think, "think_numerics": m.think_numerics,
            "think_tokens": m.think_tokens, "think_max_len": m.think_max_len,
            "think_calibration": serde_json::to_value(&m.think_calibration)?, "layout": m.layout,
            "calibration": serde_json::to_value(&m.calibration)?, "no_calibration": m.no_calibration,
            "strict_calibration": m.strict_calibration, "auto_tau": m.auto_tau, "auto_band": m.auto_band,
            "context_overflow": m.context_overflow, "truncate_head": m.truncate_head,
        });
        let mut yaml = format!(
            "max_inflight: {}\nmax_large_inflight: {}\nlong_slice_ms: {}\nmodels:\n  -\n",
            s.max_inflight, s.max_large_inflight, s.long_slice_ms
        );
        for (name, value) in fields.as_object().context("optimize: opcje modelu")? {
            if !value.is_null() {
                yaml.push_str(&format!("    {name}: {value}\n"));
            }
        }
        let parsed: ServeConfig = serde_saphyr::from_str(&yaml).context("optimize: YAML dla basal serve")?;
        let model = parsed.models.first().context("optimize: brak modelu w YAML")?;
        model.model_options.validate()?;
        model.placement()?;
        model.check_compact(name, cfg!(feature = "cuda"))?;
        crate::gemm_artifact::TableRequest::parse(&model.gemm_table)?;
        Ok(yaml)
    }
}
