//! Compact runtime options from varloop_graph_compact.py and WorkSet v2 from v6v7_ext.py.

use std::{ops::Range, path::Path};

use anyhow::{ensure, Context, Result};
use basal_core::architecture::GemmaConfig;
use candle_core::{DType, Tensor};
use serde::Deserialize;

use super::{metadata, GemmaBackend, Kv};

// Upstream defaults for models without a V6/V7 controller.
const SUFFIX: usize = 192;
const TOP_K: usize = 128;

#[derive(Default, Deserialize)]
#[serde(default)]
pub(super) struct Runtime {
    pub(super) workset: bool,
    pub(super) workset_min_len: usize,
    pub(super) p1_conf_guard: f32,
    pub(super) postcoda_clean_cd: f64,
}

impl Runtime {
    pub(super) fn load(dir: &Path, cfg: &GemmaConfig) -> Result<Self> {
        let name = "u1a16_gauge_meta.json";
        if !dir.join(name).try_exists()? {
            return Ok(Self::default());
        }
        let rt: Self = metadata(dir, name)?;
        ensure!(!rt.workset || cfg.moe.is_none(), "VarLoop workset requires a dense model");
        ensure!(
            (0.0..=1.0).contains(&rt.p1_conf_guard) && rt.postcoda_clean_cd.is_finite() && rt.postcoda_clean_cd >= 0.0,
            "invalid VarLoop guard or post-coda contrast"
        );
        Ok(rt)
    }

    pub(super) fn workset(&self, cfg: &GemmaConfig, core: Range<usize>, n: usize) -> Option<Workset> {
        if !self.workset || n <= SUFFIX + TOP_K || n < self.workset_min_len {
            return None;
        }
        let last = core.clone().rfind(|&i| !cfg.layers[i].sliding).unwrap_or(core.end - 1);
        Some(Workset { last, kv: Vec::with_capacity(core.len()), scores: None })
    }
}

/// Each core layer starts its second pass with its own first-pass keys and values.
pub(in crate::gemma) struct Workset {
    last: usize,
    kv: Vec<Kv>,
    scores: Option<Tensor>,
}

impl Workset {
    pub(in crate::gemma) fn record(&mut self, layer: usize, query: &Tensor, kv: &Kv) -> Result<()> {
        self.kv.push(kv.clone());
        if layer == self.last {
            // This prompt has one decision row. Reduce its scores now so no query view
            // keeps the full projection alive across layers.
            let (_, n, heads, _) = query.dims4()?;
            let q = query.narrow(1, n - 1, 1)?;
            let scores = GemmaBackend::grouped_scores(&q, &kv.k, DType::F32)?.reshape((heads, n))?;
            self.scores = Some(scores.max(0)?);
        }
        Ok(())
    }

    pub(super) fn select(self) -> Result<Selection> {
        let scores = self.scores.context("workset salience missing")?;
        let sal = scores.to_vec1::<f32>()?;
        let n = sal.len();
        ensure!(n > SUFFIX + TOP_K && sal.iter().all(|s| s.is_finite()), "invalid workset salience");
        let suffix = n - SUFFIX;
        let mut positions = (0..suffix as u32).collect::<Vec<_>>();
        let pooled = |i: u32| {
            let i = i as usize;
            sal[i.saturating_sub(1)].max(sal[i]).max(sal[i + 1])
        };
        // Three-position max-pool before top-k. Equal scores prefer the lower original token index.
        positions.select_nth_unstable_by(TOP_K, |&i, &j| pooled(j).total_cmp(&pooled(i)).then(i.cmp(&j)));
        positions.truncate(TOP_K);
        positions.sort_unstable();
        positions.extend(suffix as u32..n as u32);
        Ok(Selection {
            gather: Tensor::from_slice(&positions, positions.len(), scores.device())?,
            positions,
            kv: self.kv.into_iter(),
        })
    }
}

pub(super) struct Selection {
    pub(super) positions: Vec<u32>,
    gather: Tensor,
    kv: std::vec::IntoIter<Kv>,
}

impl Selection {
    pub(super) fn gather(&self, x: Tensor) -> Result<Tensor> {
        Ok(x.index_select(&self.gather, 1)?)
    }

    // Both passes visit core layers in order. Each KV pair has exactly one more use.
    pub(super) fn next_layer(&mut self) -> Result<(&Self, Kv)> {
        let kv = self.kv.next().context("workset layer KV missing")?;
        Ok((self, kv))
    }

    // Pass two owns the old K/V and core output. Write the unique selected rows in
    // place so the update needs only WorkSet-sized indices, even for long prompts.
    pub(super) fn replace(&self, first: &Tensor, changed: &Tensor) -> Result<()> {
        let mut rows = self.gather.unsqueeze(0)?;
        for dim in 2..changed.rank() {
            rows = rows.unsqueeze(dim)?;
        }
        let indices = rows.broadcast_as(changed.shape())?.contiguous()?;
        Ok(first.scatter_set(&indices, changed, 1)?)
    }
}

/// Contrast only non-outlier dimensions, preserving their RMS and the original deep outliers.
pub(super) fn clean_cd(deep: &Tensor, first: &Tensor, omega: f64) -> Result<Tensor> {
    let x = deep.to_dtype(DType::F32)?;
    let limit = ((x.sqr()?.mean_all()? + 1e-6)?.sqrt()? * 8.)?;
    let keep = x.abs()?.broadcast_le(&limit)?;
    let mask = keep.to_dtype(DType::F32)?;
    let delta = keep.where_cond(&(&x - first.to_dtype(DType::F32)?)?, &x.zeros_like()?)?;
    let candidate = (&x + (delta * omega)?)?;
    let count = mask.sum_all()?.maximum(1f32)?;
    let rms = |y: &Tensor| -> Result<Tensor> { Ok(((y * &mask)?.sqr()?.sum_all()?.div(&count)? + 1e-6)?.sqrt()?) };
    let scaled = candidate.broadcast_mul(&(rms(&x)? / rms(&candidate)?)?)?;
    Ok(keep.where_cond(&scaled, &x)?.to_dtype(deep.dtype())?)
}
