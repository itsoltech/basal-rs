//! Resolve the text profile before loading calibration, estimating memory or selecting GEMM.
use std::path::Path;

use anyhow::{Context, Result};

use crate::config::{self, ModelConfig};
use crate::models::{self, ModelId};
use crate::{GpuArgs, ModelArgs};

pub(crate) fn manifest_name(dir: &Path) -> Result<String> {
    #[derive(serde::Deserialize)]
    struct Identity {
        name: String,
    }
    let file = std::fs::File::open(dir.join("basal.json")).context("reading basal.json")?;
    let identity: Identity = serde_json::from_reader(std::io::BufReader::new(file)).context("parsing basal.json")?;
    Ok(identity.name)
}

impl GpuArgs {
    pub(crate) fn apply_device_settings(&self, m: &mut ModelConfig) {
        if self.dtype != "auto" {
            m.dtype.clone_from(&self.dtype);
        }
        m.inference_mode.clone_from(&self.inference_mode);
        m.quantization = self.quantization.clone().unwrap_or_else(|| "none".into());
        m.device = self.device;
        m.layer_split.clone_from(&self.layer_split);
        m.gemm_table = self.gemm_table.as_ref().map_or_else(|| "auto".into(), |t| t.display().to_string());
        m.state_cache_mb = self.state_cache_mb;
    }

    pub(crate) fn configure_model(&mut self, model: &ModelArgs) -> Result<ModelConfig> {
        let mut m = config::model_ref(&model.model)?;
        m.model_options = self.model_options.clone();
        m.media = self.media;
        self.apply_device_settings(&mut m);
        m.resolve_omni(&self.kernels, &self.readout)?;
        self.model_options.clone_from(&m.model_options);
        Ok(m)
    }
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
        if let Some(entry) = entry.filter(|e| matches!(e.id, ModelId::Omni20Nano | ModelId::Omni20Mini)) {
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

    /// Use total capacity, never transient free memory, to keep calibration stable across restarts.
    /// The manifest loader still verifies the actual model name, dimensions and two-way contract.
    pub(crate) fn select_omni(&mut self, id: ModelId, cap: (u32, u32), bytes: u64) {
        let options = &mut self.model_options;
        let small = bytes <= 10 << 30;
        if !matches!(id, ModelId::Omni20Nano | ModelId::Omni20Mini)
            || cap.0 < 8
            || (cap != (8, 9) && !options.wants_tables())
            || options.is_edge()
            || matches!(options.table_offload.as_deref(), Some("off"))
            || (options.table_offload.as_deref() == Some("auto") && !small)
            || options.gemma_host_layers.unwrap_or(0) != 0
            || options.exits_enabled()
            || options.think.as_deref().is_some_and(|t| t != "off")
            || self.media
            || self.state_cache_mb != 0
            || self.layer_split.is_some()
            || self.replica_devices.is_some()
            || self.quantization != "none"
            || self.inference_mode != "auto"
            || !matches!(self.dtype.as_str(), "auto" | "bf16")
            || !matches!(self.gemm_table.as_str(), "auto" | "none")
        {
            return;
        }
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
