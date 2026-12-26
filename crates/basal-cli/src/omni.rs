//! Resolve the text profile before loading calibration, estimating memory or selecting GEMM.
use std::path::Path;

use anyhow::{Context, Result};

use crate::config::ModelConfig;
use crate::models::{self, ModelId};

/// Use total CUDA capacity or the recommended Metal working set, independent of transient allocations.
pub(crate) fn auto_table_offload(bytes: u64) -> bool {
    bytes <= 10 << 30
}

pub(crate) fn manifest_name(dir: &Path) -> Result<String> {
    #[derive(serde::Deserialize)]
    struct Identity {
        name: String,
    }
    let file = std::fs::File::open(dir.join("basal.json")).context("reading basal.json")?;
    let identity: Identity = serde_json::from_reader(std::io::BufReader::new(file)).context("parsing basal.json")?;
    Ok(identity.name)
}

impl ModelConfig {
    pub(crate) fn resolve_omni(&mut self, kernels: &str, readout: &str) -> Result<()> {
        if !cfg!(feature = "cuda") || self.model_options.is_edge() || kernels != "fused" || readout != "f32" {
            return Ok(());
        }
        let entry = match &self.path {
            Some(dir) => models::by_name(&manifest_name(dir)?),
            None => self.repo.as_deref().and_then(models::by_repo),
        };
        if let Some(entry) = entry.filter(|e| self.supports_omni(e.id)) {
            let device = self.device();
            let cap = basal_gpu::gpu_identity(device)?.compute_capability;
            let bytes = basal_gpu::gpu_memory(device)?.budget_bytes;
            self.select_omni(entry.id, cap, bytes);
            if self.model_options.omni_document {
                let weights = if self.model_options.is_w8a16() { "W8A16" } else { "BF16" };
                crate::note!("{}: Omni document profile, {weights}, host tables", entry.name());
            }
        }
        Ok(())
    }

    pub(crate) fn supports_omni(&self, id: ModelId) -> bool {
        let options = &self.model_options;
        matches!(id, ModelId::Omni20Nano | ModelId::Omni20Mini)
            && !options.is_edge()
            && options.table_offload.as_deref() != Some("off")
            && options.gemma_host_layers.unwrap_or(0) == 0
            && !options.exits_enabled()
            && matches!(options.think.as_deref(), None | Some("off"))
            && !options.has_think_options()
            && !self.media
            && self.state_cache_mb == 0
            && self.layer_split.is_none()
            && self.replica_devices.is_none()
            && self.quantization == "none"
            && self.inference_mode == "auto"
            && matches!(self.dtype.as_str(), "auto" | "bf16")
            && matches!(self.gemm_table.as_str(), "auto" | "none")
    }

    /// The manifest loader still verifies the actual model name, dimensions and two-way contract.
    pub(crate) fn select_omni(&mut self, id: ModelId, cap: (u32, u32), bytes: u64) {
        let small = auto_table_offload(bytes);
        if !self.supports_omni(id)
            || cap.0 < 8
            || (cap != (8, 9) && !self.model_options.wants_tables())
            || (self.model_options.table_offload.as_deref() == Some("auto") && !small)
        {
            return;
        }
        let options = &mut self.model_options;
        // Only the unqualified Mini default can change weight format. Explicit dense
        // precision, table placement and user calibration retain their meaning.
        if id == ModelId::Omni20Mini
            && small
            && self.dtype == "auto"
            && options.mode.is_none()
            && options.table_offload.is_none()
            && options.calibration.is_none()
            && !options.no_calibration
        {
            options.mode = Some("int8".into());
        }
        options.table_offload = Some("on".into());
        options.omni_document = true;
    }
}
