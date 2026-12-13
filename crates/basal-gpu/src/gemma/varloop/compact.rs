//! WorkSet v2 and post-coda contrast for Compact and V6/V7 checkpoints.

use std::ops::Range;

use anyhow::{ensure, Context, Result};
use basal_core::architecture::GemmaConfig;
use basal_core::calibration::VarLoopRuntime;
use candle_core::{DType, Tensor};

use super::{Feedback, Kv};

/// One full K/V pair per core layer. Tokens outside the current selection keep their last updates.
pub(in crate::gemma) struct Workset {
    last: usize,
    suffix: usize,
    top_k: usize,
    kv: Vec<Kv>,
    scores: Option<Tensor>,
    first_scores: Option<Tensor>,
}

impl Workset {
    pub(super) fn new(rt: VarLoopRuntime, cfg: &GemmaConfig, core: Range<usize>, n: usize) -> Option<Self> {
        if !rt.workset || n <= rt.suffix + rt.top_k || n < rt.workset_min_len {
            return None;
        }
        let last = core.clone().rfind(|&i| !cfg.layers[i].sliding).unwrap_or(core.end - 1);
        Some(Self {
            last,
            suffix: rt.suffix,
            top_k: rt.top_k,
            kv: Vec::with_capacity(core.len()),
            scores: None,
            first_scores: None,
        })
    }

    pub(in crate::gemma) fn update(
        &mut self,
        layer: usize,
        query: &Tensor,
        mut kv: Kv,
        feedback: Option<&Feedback<'_>>,
    ) -> Result<Kv> {
        if let Some((s, j)) = feedback.and_then(|f| f.selection) {
            let old = self.kv.get_mut(j).context("workset layer KV missing")?;
            kv = Kv { k: s.merge(&old.k, &kv.k)?, v: s.merge(&old.v, &kv.v)?, start: 0 };
            if !s.reselect {
                return Ok(kv);
            }
            *old = kv.clone();
        } else {
            self.kv.push(kv.clone());
        }
        if layer == self.last {
            // The readout is last even in a sparse query. Score it against all keys after the update.
            let (_, queries, heads, d) = query.dims4()?;
            let (_, n, kv_heads, _) = kv.k.dims4()?;
            let q = query.narrow(1, queries - 1, 1)?.reshape((kv_heads, heads / kv_heads, d))?.to_dtype(DType::F32)?;
            let k = kv.k.squeeze(0)?.transpose(0, 1)?.contiguous()?.to_dtype(DType::F32)?;
            let scores = q.matmul(&k.transpose(1, 2)?)?.reshape((heads, n))?;
            self.scores = Some(scores.max(0)?);
        }
        Ok(kv)
    }

    pub(super) fn select(&mut self, reselect: bool) -> Result<Selection> {
        let scores = self.scores.take().context("workset salience missing")?;
        // Pass 2 ranks raw pass-1 salience. For passes 3 and 4, mix independently pooled
        // and normalized rows, always keeping pass 1 as the reference.
        let blended = self.first_scores.is_some();
        let scores = if let Some(first) = &self.first_scores {
            ((first * 0.45)? + (normalized_salience(&scores)? * 0.55)?)?
        } else {
            if reselect {
                self.first_scores = Some(normalized_salience(&scores)?);
            }
            scores
        };
        let sal = scores.to_vec1::<f32>()?;
        let n = sal.len();
        ensure!(n > self.suffix + self.top_k && sal.iter().all(|s| s.is_finite()), "invalid workset salience");
        let suffix = n - self.suffix;
        let mut positions = (0..suffix as u32).collect::<Vec<_>>();
        let score = |i: u32| {
            let i = i as usize;
            if blended {
                sal[i]
            } else {
                sal[i.saturating_sub(1)].max(sal[i]).max(sal[i + 1])
            }
        };
        // Equal scores prefer the lower original token index.
        positions.select_nth_unstable_by(self.top_k, |&i, &j| score(j).total_cmp(&score(i)).then(i.cmp(&j)));
        positions.truncate(self.top_k);
        positions.sort_unstable();
        positions.extend(suffix as u32..n as u32);
        let mut restore = (0..n as u32).collect::<Vec<_>>();
        for (local, &original) in positions.iter().enumerate() {
            restore[original as usize] = (n + local) as u32;
        }
        Ok(Selection {
            gather: Tensor::from_slice(&positions, positions.len(), scores.device())?,
            restore: Tensor::from_vec(restore, n, scores.device())?,
            positions,
            reselect,
        })
    }
}

// v6v7_ext.score_salience_v2 and zscore_rows. Include the mandatory suffix in the
// three-position max pool and sample standard deviation of this unpadded FP32 row.
fn normalized_salience(scores: &Tensor) -> Result<Tensor> {
    let n = scores.dim(0)?;
    let padded = scores.pad_with_same(0, 1, 1)?;
    let pooled = padded.narrow(0, 0, n)?.maximum(scores)?.maximum(&padded.narrow(0, 2, n)?)?;
    let centered = pooled.broadcast_sub(&pooled.mean(0)?)?;
    let std = (centered.sqr()?.sum_all()? / (n - 1) as f64)?.sqrt()?.maximum(1e-5f32)?;
    Ok(centered.broadcast_div(&std)?)
}

pub(super) struct Selection {
    pub(super) positions: Vec<u32>,
    gather: Tensor,
    restore: Tensor,
    reselect: bool,
}

impl Selection {
    pub(super) fn gather(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.index_select(&self.gather, 1)?)
    }

    // K/V and the core output are [1, tokens, ...]. Replace only selected positions.
    pub(super) fn merge(&self, previous: &Tensor, changed: &Tensor) -> Result<Tensor> {
        Ok(Tensor::cat(&[previous, changed], 1)?.index_select(&self.restore, 1)?)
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
