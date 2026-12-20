//! One interpretation of U1 projections for the manifest, memory estimates and GPU loader.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde::Deserialize;

use crate::architecture::GemmaConfig;

// Only an omitted setting inherits the controller default. Reject explicit nulls.
fn setting<'de, T: Deserialize<'de>, D: serde::Deserializer<'de>>(input: D) -> Result<Option<T>, D::Error> {
    T::deserialize(input).map(Some)
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub(crate) struct Metadata {
    name: String,
    spec: Option<String>,
    u1_layers: Vec<usize>,
    physical_compact: bool,
    compact_format: Option<String>,
    quantizer: Option<String>,
    rowfp8_layers: Vec<usize>,
    u1_embed: bool,
    embed_scale: Option<f64>,
    pub(crate) expert_format: Option<String>,
    experts_per_layer: Option<usize>,
    top_k_experts: Option<usize>,
    pub(crate) fp8_experts: bool,
    pub(crate) skip_pad: bool,
    pub(crate) fast_kernels: bool,
    #[serde(deserialize_with = "setting")]
    pub(crate) workset: Option<bool>,
    pub(crate) workset_min_len: usize,
    #[serde(deserialize_with = "setting")]
    pub(crate) postcoda_clean_cd: Option<f64>,
    #[serde(deserialize_with = "setting")]
    pub(crate) p1_conf_guard: Option<f64>,
}

/// Validated checkpoint layout. The layer specification is derived from the same indices used
/// to select weights, including on checkpoints that omit the legacy `spec` field.
pub struct U1Gauge {
    pub(crate) meta: Metadata,
    spec: String,
}

impl U1Gauge {
    /// Read the optional gauge. A caller selecting a named Edge or Compact must require its presence.
    pub fn load(dir: &Path, cfg: &GemmaConfig) -> Result<Option<Self>> {
        let Some(gauge) = Self::read(dir, cfg.moe.is_some())? else { return Ok(None) };
        ensure!(cfg.text_only, "U1 requires a Gemma text checkpoint");
        ensure!(gauge.u1_layers().iter().all(|&i| i < cfg.layers.len()), "U1 layer outside Gemma's layer range");
        gauge.meta.validate_format(cfg)?;
        Ok(Some(gauge))
    }

    /// Also used to resolve default VarLoop settings without loading a manifest.
    pub(crate) fn read(dir: &Path, moe: bool) -> Result<Option<Self>> {
        let path = dir.join("u1a16_gauge_meta.json");
        if !path.try_exists()? {
            return Ok(None);
        }
        let mut meta: Metadata =
            serde_json::from_value(super::read_varloop_json(&path)?).context("invalid u1a16_gauge_meta.json")?;
        ensure!(!meta.name.is_empty(), "missing U1 checkpoint name");
        ensure!(
            !meta.u1_layers.is_empty() && meta.u1_layers.windows(2).all(|p| p[0] < p[1]),
            "expected unique, increasing U1 layers"
        );
        ensure!(meta.rowfp8_layers.is_empty(), "U1 with RowFP8 layers is unsupported");
        ensure!(meta.workset != Some(true) || !moe, "VarLoop workset requires a dense model");
        ensure!(
            meta.p1_conf_guard.is_none_or(|v| (0.0..=1.0).contains(&v))
                && meta.postcoda_clean_cd.is_none_or(|v| v.is_finite() && v >= 0.0),
            "invalid VarLoop guard or post-coda contrast"
        );
        // Upstream signs only effective settings. Padding is skipped only in the MoE path.
        meta.skip_pad &= moe;
        // Edge uses the specification in the cache filename. Never take a path component from JSON.
        let spec = if meta.u1_layers == [1, 2, 3, 4, 6, 7, 8, 9, 10, 37, 38, 39, 40, 42, 43, 44, 45] {
            "outer17".to_owned()
        } else {
            meta.u1_layers.iter().map(usize::to_string).collect::<Vec<_>>().join(",")
        };
        ensure!(
            meta.spec.as_ref().map_or(meta.quantizer.is_some(), |recorded| *recorded == spec),
            "missing or inconsistent U1 layer specification"
        );
        Ok(Some(Self { meta, spec }))
    }

    pub fn name(&self) -> &str {
        &self.meta.name
    }

    /// Canonical layer identifier, safe to include in an Edge cache filename.
    pub fn spec(&self) -> &str {
        &self.spec
    }

    /// Strictly increasing decoder indices with packed attention and shared MLP projections.
    pub fn u1_layers(&self) -> &[usize] {
        &self.meta.u1_layers
    }

    pub fn u1_embed(&self) -> bool {
        self.meta.u1_embed
    }

    pub fn physical_compact(&self) -> bool {
        self.meta.physical_compact
    }

    /// The had16 MSE quantizer selects fused BF16 and chunked long inputs in upstream VarLoop.
    pub fn chunk_long(&self) -> bool {
        self.meta.quantizer.is_some()
    }

    /// Expert Compact packs the routed experts in every layer, including the BF16 boundary layers.
    pub fn packed_experts(&self) -> bool {
        self.meta.expert_format.is_some()
    }
}

impl Metadata {
    fn validate_format(&self, cfg: &GemmaConfig) -> Result<()> {
        if !self.physical_compact {
            ensure!(
                !self.name.ends_with("-compact")
                    && self.compact_format.is_none()
                    && self.quantizer.is_none()
                    && self.expert_format.is_none()
                    && !self.u1_embed,
                "inconsistent U1 Edge metadata"
            );
            return Ok(());
        }
        ensure!(!self.name.ends_with("-edge"), "Edge cannot use a physical Compact checkpoint");
        ensure!(
            self.embed_scale.is_none_or(|scale| scale as f32 == (cfg.hidden as f64).sqrt() as f32),
            "U1 embedding scale differs from Gemma's sqrt(hidden)"
        );
        let expert = self.name == "basal-cortex-1.0-expert-compact";
        let max = self.name == "basal-cortex-1.0-max-compact";
        if expert || max {
            ensure!(
                self.quantizer.as_deref() == Some("had16_mse_int4_g32_v1") && self.u1_embed && !self.fp8_experts,
                "Max Compact and Expert Compact require packed U1 embeddings and had16_mse_int4_g32_v1"
            );
            ensure!(cfg.unified == max, "Compact architecture mismatch");
        } else {
            ensure!(self.quantizer.is_none(), "unsupported U1 quantizer for {}", self.name);
        }
        if expert {
            let moe = cfg.moe.as_ref().context("Expert Compact requires Gemma MoE")?;
            ensure!(
                self.compact_format.as_deref() == Some("basal_u1a16_moe_v1")
                    && self.expert_format.as_deref() == Some("had16_int4_g32_v1")
                    && self.experts_per_layer == Some(moe.experts)
                    && self.top_k_experts == Some(moe.top_k),
                "Expert Compact requires had16_int4_g32_v1 with the configured expert count and top-k"
            );
        } else {
            ensure!(
                self.compact_format.as_deref() == Some("basal_u1a16_compact_v1")
                    && self.expert_format.is_none()
                    && cfg.moe.is_none(),
                "expected a dense U1 Compact checkpoint"
            );
        }
        Ok(())
    }
}
