//! Native Gemma 4 GGUF decision backend. Each prompt is independent, including causal fallback rows.

use std::path::Path;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use basal_core::architecture::GemmaConfig;
use basal_core::manifest::gguf_content_sha256;
use basal_core::pack::Packed;
use basal_core::Backend;
use serde_json::{json, Value};

mod native;

const MAX_TWO_WAY: usize = 4096;
const MAX_CAUSAL: usize = 8192;

/// Owns one basal-edge model. Forward and head access require an exclusive borrow.
pub struct EdgeBackend {
    model: native::Model,
    description: Value,
    batch_tokens: usize,
    context: usize,
    softcap: f32,
    gate: Option<std::sync::Arc<basal_core::gate::Gate>>,
    /// Seconds spent verifying the GGUF and loading the native model.
    pub load_s: f64,
}

impl EdgeBackend {
    /// Load a trusted GGUF matching the manifest's full content digest. Keep the weights and path unchanged
    /// from the start of this call through model destruction. `BASAL_EDGE_LIB` must point to a trusted
    /// absolute library path, including trusted ggml modules in its directory. On dynamic or Vulkan builds,
    /// preset `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` before process startup or load before starting threads
    /// that access the environment, since upstream can set the variable at first registration.
    pub fn load(
        path: &Path,
        cfg: &GemmaConfig,
        device: &str,
        threads: usize,
        gpu_mb: u64,
        batch_tokens: usize,
        content_sha256: &str,
    ) -> Result<Self> {
        let start = Instant::now();
        cfg.validate()?;
        let softcap = cfg.softcap as f32;
        ensure!(softcap.is_finite() && softcap > 0.0, "invalid Edge FP32 softcap");
        ensure!(matches!(device, "auto" | "cpu" | "cuda" | "metal" | "vulkan"), "unknown Edge device {device:?}");
        ensure!(batch_tokens > 0, "Edge batch token limit must be positive");
        // Resolve once for both the content check and native mmap. ABI v1 accepts only a path.
        let path = path.canonicalize().context("cannot resolve Edge GGUF")?;
        ensure!(gguf_content_sha256(&path)? == content_sha256, "Edge GGUF differs from the model manifest");
        let (model, desc) = native::Model::load(&path, cfg, device, threads, gpu_mb, batch_tokens)?;
        let resolved = device_type(&desc)?;
        ensure!(device == "auto" || device == resolved, "requested Edge {device}, got {resolved}");
        let threads = if resolved == "cpu" {
            desc.split_whitespace().find_map(|s| s.strip_prefix("threads=")?.parse::<u32>().ok())
        } else {
            None
        };
        // Upstream serving_numerics omits the variable startup probe duration.
        let numerics =
            desc.split_whitespace().filter(|s| !s.starts_with("cuda_check_ms=")).collect::<Vec<_>>().join(" ");
        let context = batch_tokens.min(MAX_CAUSAL).min(cfg.max_positions);
        let description = json!({
            "backend": "edge", "architecture": "gemma4", "device": resolved,
            "edge_threads": threads, "edge": numerics, "precision": "GGUF",
            "readout": "FP32 code rows, final logit softcap", "state_cache": false,
            "context": context, "edge_batch_tokens": batch_tokens, "model_content_sha256": content_sha256,
        });
        Ok(Self {
            model,
            description,
            batch_tokens,
            context,
            softcap,
            gate: None,
            load_s: start.elapsed().as_secs_f64(),
        })
    }

    fn readout(&mut self, hidden: &[f32], codes: &[u32]) -> Result<Vec<f32>> {
        // Keep CodeReadout.probs_each order and bound FP32 head storage for large code lists.
        let mut logits = Vec::with_capacity(codes.len());
        for group in codes.chunks(256) {
            let head = self.model.head_rows(group)?;
            for weights in head.chunks_exact(hidden.len()) {
                let z: f32 = hidden.iter().zip(weights).map(|(h, w)| h * w).sum();
                ensure!(z.is_finite(), "non-finite Edge code logit");
                logits.push((z / self.softcap).tanh() * self.softcap);
            }
        }
        Ok(logits)
    }
}

fn device_type(desc: &str) -> Result<&'static str> {
    let name = desc.split_whitespace().next().unwrap_or_default().to_ascii_lowercase();
    for kind in ["cpu", "cuda", "vulkan", "metal"] {
        if name.starts_with(kind) {
            return Ok(kind);
        }
    }
    if name.starts_with("mtl") {
        return Ok("metal");
    }
    bail!("unknown basal-edge device in model description")
}

impl Backend for EdgeBackend {
    fn set_gate(&mut self, gate: std::sync::Arc<basal_core::gate::Gate>, _urgent: bool) {
        self.gate = Some(gate);
    }

    fn describe(&self) -> Value {
        self.description.clone()
    }

    fn letter_logits(&mut self, rows: &[&Packed], letters: &[&[Vec<u32>]]) -> Result<Vec<Vec<Vec<f32>>>> {
        ensure!(rows.len() == letters.len(), "Edge row and readout counts differ");
        for (row, codes) in rows.iter().zip(letters) {
            let n = row.ids.len();
            let limit = if row.two_way { self.context.min(MAX_TWO_WAY) } else { self.context };
            ensure!((1..=limit).contains(&n), "Edge prompt length {n} outside 1..={limit}");
            // Packed::isolated uses the root, while pack_slices([prefix]) uses a child of an empty root.
            ensure!(
                row.last == [n - 1]
                    && codes.len() == 1
                    && !codes[0].is_empty()
                    && row.pos.iter().copied().eq(0..n as u32)
                    && row.node.len() == n
                    && matches!(row.parent.as_slice(), [-1] | [-1, 0])
                    && row.node.iter().all(|&b| b as usize == row.parent.len() - 1),
                "Edge requires one isolated prompt and one final readout per row"
            );
            self.model.validate_ids(&row.ids, &codes[0])?;
        }

        // Match upstream's stable length sort and unpadded token budget. Directions are already decided
        // for the original request by basal_core, before any sorting or splitting.
        let mut order: Vec<_> = (0..rows.len()).collect();
        order.sort_by_key(|&i| rows[i].ids.len());
        let mut out = vec![Vec::new(); rows.len()];
        let mut remaining = order.as_slice();
        while let Some((&first, tail)) = remaining.split_first() {
            let mut tokens = rows[first].ids.len();
            let mut count = 1;
            for &i in tail {
                let n = rows[i].ids.len();
                if n > self.batch_tokens - tokens {
                    break;
                }
                count += 1;
                tokens += n;
            }
            let (batch, rest) = remaining.split_at(count);
            let gate = self.gate.clone();
            let _guard = gate.as_ref().map(|g| g.enter(true));
            let states = self.model.forward(rows, batch, tokens)?;
            for (&i, hidden) in batch.iter().zip(states.chunks_exact(self.model.hidden())) {
                out[i].push(self.readout(hidden, &letters[i][0])?);
            }
            remaining = rest;
        }
        Ok(out)
    }
}
