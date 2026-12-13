//! Cortex V6/V7 recurrent overlays and the bridge into the coda (basal-engine 3.0.5, v6v7_ext.py).

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use basal_core::architecture::GemmaConfig;
use basal_core::calibration::VarLoopController;
use candle_core::{DType, Device, Tensor, D};

use super::{norm, Sidecar};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::gemma) enum Projection {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

pub(in crate::gemma) struct Controller {
    eps: f64,
    phi: Tensor,
    tau_anchor: Tensor,
    coda_start: usize,
    overlays: BTreeMap<(usize, Projection), Overlay>,
    wrapup: Option<WrapUp>,
    skip: Option<Skip>,
}

#[derive(Default)]
struct Overlay {
    lora: Option<TauLora>,
    mole: Option<Mole>,
}

struct TauLora {
    a: Tensor,
    b: Tensor,
    tau_gate: Tensor,
    scale: f64,
}

struct Mole {
    a: Tensor,
    b: Tensor,
    router: Tensor,
    router_phi: Tensor,
    priority: Tensor,
    rank: usize,
}

struct WrapUp {
    norm: Tensor,
    down: Tensor,
    gate: Tensor,
    tau_mod: Tensor,
    up: Tensor,
}

struct Skip {
    norm: Tensor,
    gate: Tensor,
    bias: Tensor,
    query: Tensor,
    history_bias: Tensor,
}

impl Sidecar<'_> {
    // Discover variable widths here, then validate the full shape against the decoder on upload.
    fn dimensions<const N: usize>(&self, name: &str) -> Result<[usize; N]> {
        let view = self.tensors.get(name).with_context(|| format!("{}: missing {name}", self.file))?;
        let dims: [usize; N] = view.shape().try_into().with_context(|| format!("{name}: expected {N} dimensions"))?;
        ensure!(!dims.contains(&0), "{name}: empty controller tensor");
        Ok(dims)
    }

    fn fp32(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let count = shape.iter().copied().try_fold(1usize, usize::checked_mul);
        ensure!(count.is_some_and(|n| (1..=i32::MAX as usize).contains(&n)), "{name}: invalid controller tensor size");
        self.load(name, shape, DType::F32)
    }
}

// Gemma's prompt bound covers decoder widths. Controller ranks and expert counts come from a separate file.
fn project(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let (output, input) = weight.dims2()?;
    ensure!(x.dim(D::Minus1)? == input, "controller projection input width mismatch");
    ensure!(x.elem_count() / input <= i32::MAX as usize / output, "controller activation exceeds CUDA indexing");
    super::linear(x, weight)
}

impl Controller {
    pub(super) fn load(
        dir: &Path,
        kind: VarLoopController,
        cfg: &GemmaConfig,
        core: Range<usize>,
        eps: f64,
        dev: &Device,
    ) -> Result<Self> {
        ensure!(!core.is_empty() && core.end < cfg.layers.len(), "invalid controller core range");
        ensure!(eps.is_finite() && eps > 0.0, "invalid controller RMS epsilon");
        let v7 = matches!(kind, VarLoopController::V7);
        let file = Sidecar::open_controller(dir, kind.file(), dev)?;
        let h = cfg.hidden;
        let tau_anchor = file.fp32("tau_anchor", &[4, h])?;
        let skip = Skip::load(&file, h)?;
        let tensors = file.tensors.tensors();
        let wrapup = if v7 && tensors.iter().any(|(key, _)| key.starts_with("wrapup_bridge.")) {
            let [rank, _] = file.dimensions::<2>("wrapup_bridge.down.weight")?;
            Some(WrapUp {
                norm: file.fp32("wrapup_bridge.norm.weight", &[h])?,
                down: file.fp32("wrapup_bridge.down.weight", &[rank, h])?,
                gate: file.fp32("wrapup_bridge.act_gate.weight", &[rank, h])?,
                tau_mod: file.fp32("wrapup_bridge.tau_mod", &[4, rank])?,
                up: file.fp32("wrapup_bridge.up.weight", &[h, rank])?,
            })
        } else {
            None
        };
        // Discover each overlay from any of its members, so a missing lora_A cannot silently disable it.
        let prefixes =
            tensors.iter().filter_map(|(key, _)| key.rsplit_once('.').map(|(p, _)| p)).collect::<BTreeSet<_>>();
        let mut overlays = BTreeMap::<_, Overlay>::new();
        for prefix in prefixes {
            let (suffix, range, mole) = if let Some(s) = prefix.strip_prefix("coda_overlays.coda_") {
                (s, core.end..cfg.layers.len(), false)
            } else if let Some(s) = prefix.strip_prefix("deep_overlays.core_") {
                (s, core.clone(), false)
            } else if let Some(s) = prefix.strip_prefix("mole_overlays.mole_") {
                (s, core.clone(), true)
            } else {
                continue;
            };
            let (index, name) = suffix.split_once('_').with_context(|| format!("invalid controller key {prefix}"))?;
            let i: usize = index.parse().with_context(|| format!("invalid controller layer in {prefix}"))?;
            ensure!(range.contains(&i) && index == i.to_string(), "{prefix}: expected layer in {range:?}");
            let layer = &cfg.layers[i];
            let q = layer.heads * layer.head_dim;
            let kv = layer.kv_heads * layer.head_dim;
            let (projection, input, output) = match name {
                "self_attn_q_proj" => (Projection::Q, h, q),
                "self_attn_k_proj" => (Projection::K, h, kv),
                "self_attn_v_proj" if !layer.key_equals_value => (Projection::V, h, kv),
                "self_attn_o_proj" => (Projection::O, q, h),
                "mlp_gate_proj" => (Projection::Gate, h, layer.intermediate),
                "mlp_up_proj" => (Projection::Up, h, layer.intermediate),
                "mlp_down_proj" => (Projection::Down, layer.intermediate, h),
                _ => bail!("{prefix}: no such Gemma projection"),
            };
            let entry = overlays.entry((i, projection)).or_default();
            let a = format!("{prefix}.lora_A");
            let b = format!("{prefix}.lora_B");
            if mole {
                let [k, rank, _] = file.dimensions::<3>(&a)?;
                // Flatten (expert, rank) in the same order for both contractions of the MoLE einsum.
                let width = k.checked_mul(rank).context("MoLE width overflow")?;
                ensure!(k <= 1 << 24, "{prefix}: too many experts for exact FP32 indices");
                entry.mole = Some(Mole {
                    a: file.fp32(&a, &[k, rank, input])?.reshape((width, input))?,
                    b: file.fp32(&b, &[k, output, rank])?.transpose(0, 1)?.contiguous()?.reshape((output, width))?,
                    router: file.fp32(&format!("{prefix}.router_w"), &[k, input])?,
                    router_phi: file.fp32(&format!("{prefix}.router_phi"), &[4, k])?,
                    priority: Tensor::arange_step(k as f32, 0., -1., dev)?,
                    rank,
                });
            } else {
                let [rank, _] = file.dimensions::<2>(&a)?;
                entry.lora = Some(TauLora {
                    a: file.fp32(&a, &[rank, input])?,
                    b: file.fp32(&b, &[output, rank])?,
                    tau_gate: file.fp32(&format!("{prefix}.tau_gate"), &[4, rank])?,
                    scale: 16.0 / (rank as f64).sqrt(),
                });
            }
        }
        // phi_causal for zero-based passes 1, 2 and 3. Pass 0 never uses the controller.
        let phi = Tensor::new(&[[1f32, 0., 1., 0.], [1., 0.5, 0.5, 1.], [1., 1., 0., 0.]], dev)?;
        dev.synchronize()?;
        Ok(Self { eps, phi, tau_anchor, coda_start: core.end, overlays, wrapup, skip })
    }

    fn phi(&self, pass: usize) -> Result<Tensor> {
        ensure!((1..=3).contains(&pass), "invalid controller pass index {pass}");
        Ok(self.phi.narrow(0, pass - 1, 1)?)
    }

    pub(super) fn has_skip(&self) -> bool {
        self.skip.is_some()
    }

    pub(super) fn mod_anchor(&self, x: &Tensor, pass: usize) -> Result<Tensor> {
        if pass == 0 {
            return Ok(x.clone());
        }
        let shift = self.phi(pass)?.matmul(&self.tau_anchor)?.to_dtype(x.dtype())?;
        Ok(x.broadcast_add(&shift)?)
    }

    pub(in crate::gemma) fn apply(
        &self,
        layer: usize,
        projection: Projection,
        pass: usize,
        x: &Tensor,
        mut y: Tensor,
    ) -> Result<Tensor> {
        if pass == 0 {
            return Ok(y);
        }
        let Some(overlay) = self.overlays.get(&(layer, projection)) else { return Ok(y) };
        // CodaEntry starts at P2, DeepCore at P3. Round each update separately before adding MoLE.
        let lora = overlay.lora.as_ref().filter(|_| layer >= self.coda_start || pass >= 2);
        if lora.is_none() && overlay.mole.is_none() {
            return Ok(y);
        }
        let phi = self.phi(pass)?;
        let dtype = y.dtype();
        let x = x.to_dtype(DType::F32)?;
        if let Some(lora) = lora {
            let h = project(&x, &lora.a)?;
            let gate = (phi.matmul(&lora.tau_gate)? + 1.0)?;
            let delta = (project(&h.broadcast_mul(&gate)?, &lora.b)? * lora.scale)?;
            y = (y + delta.to_dtype(dtype)?)?;
        }
        if let Some(mole) = &overlay.mole {
            y = (y + mole.delta(&x, &phi)?.to_dtype(dtype)?)?;
        }
        Ok(y)
    }

    pub(super) fn format_for_coda(&self, mut x: Tensor, history: Vec<Tensor>, pass: usize) -> Result<Tensor> {
        if pass == 0 {
            return Ok(x);
        }
        if let Some(w) = &self.wrapup {
            let f = x.to_dtype(DType::F32)?;
            let input = norm(&f, Some(&w.norm), self.eps)?;
            let z = (project(&input, &w.gate)?.silu()? * project(&input, &w.down)?)?;
            let gate = (self.phi(pass)?.matmul(&w.tau_mod)? + 1.0)?;
            x = (f + project(&z.broadcast_mul(&gate)?, &w.up)?)?.to_dtype(x.dtype())?;
        }
        match &self.skip {
            Some(skip) if !history.is_empty() => skip.mix(&x, history, self.eps),
            _ => Ok(x),
        }
    }
}

impl Mole {
    // Break ties by lower expert index, as in the CUDA top-k gather described in
    // v6v7_ext.py. Compare scores before applying priorities, even for near ties.
    fn winner(&self, scores: &Tensor) -> Result<Tensor> {
        let tied = scores.broadcast_eq(&scores.max_keepdim(D::Minus1)?)?.to_dtype(DType::F32)?;
        let ranked = tied.broadcast_mul(&self.priority)?;
        Ok(ranked.broadcast_eq(&ranked.max_keepdim(D::Minus1)?)?.to_dtype(DType::F32)?)
    }

    fn delta(&self, x: &Tensor, phi: &Tensor) -> Result<Tensor> {
        let k = self.router.dim(0)?;
        let logits = project(&norm(x, None, 1e-6)?, &self.router)?.broadcast_add(&phi.matmul(&self.router_phi)?)?;
        let probs = candle_nn::ops::softmax_last_dim(&logits)?;
        let top = if k <= 2 {
            probs.clone()
        } else {
            let first = self.winner(&probs)?;
            // Move the winner strictly below zero even when softmax rounds it to one.
            let second = self.winner(&(&probs - (&first * 2.0)?)?)?;
            (&probs * (first + second)?)?
        };
        let sparse = top.broadcast_div(&top.sum_keepdim(D::Minus1)?.maximum(1e-6f32)?)?;
        let gate = ((sparse * 0.92)? + (probs * 0.08)?)?;
        let h = project(x, &self.a)?;
        let weighted = h.reshape(((), k, self.rank))?.broadcast_mul(&gate.reshape(((), k, 1))?)?;
        Ok((project(&weighted.reshape(h.shape())?, &self.b)? * (12.0 / (self.rank as f64).sqrt()))?)
    }
}

impl Skip {
    fn load(file: &Sidecar<'_>, h: usize) -> Result<Option<Self>> {
        let [width, _] = file.dimensions::<2>("coda_skip_gate.weight")?;
        ensure!(width == 1 || width == h, "coda_skip_gate.weight: expected 1 or {h} outputs");
        let [len] = file.dimensions::<1>("coda_hist_bias")?;
        let skip = Self {
            norm: file.fp32("coda_skip_norm.weight", &[h])?,
            gate: file.fp32("coda_skip_gate.weight", &[width, h])?,
            bias: file.fp32("coda_skip_gate.bias", &[width])?,
            query: (file.fp32("coda_hist_query", &[h])? / (h as f64).sqrt())?,
            history_bias: file.fp32("coda_hist_bias", &[len])?,
        };
        let active = skip.gate.abs()?.max_all()?.to_scalar::<f32>()? > 0.0
            || skip.bias.abs()?.max_all()?.to_scalar::<f32>()? > 0.0;
        Ok(active.then_some(skip))
    }

    fn mix(&self, x: &Tensor, history: Vec<Tensor>, eps: f64) -> Result<Tensor> {
        let rms = |v: &Tensor| -> Result<Tensor> { Ok((v.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?) };
        let f = x.to_dtype(DType::F32)?;
        let reference = rms(&f)?;
        let mut states = Vec::with_capacity(history.len());
        let mut scores = Vec::with_capacity(history.len());
        let last = self.history_bias.dim(0)? - 1;
        for (i, state) in history.into_iter().enumerate() {
            ensure!(state.shape() == f.shape(), "controller history shape mismatch");
            let state = state.to_dtype(DType::F32)?;
            let scaled = state.broadcast_mul(&(&reference / rms(&state)?)?)?;
            let score = scaled.broadcast_mul(&self.query)?.sum_keepdim(D::Minus1)?;
            scores.push(score.broadcast_add(&self.history_bias.narrow(0, i.min(last), 1)?)?);
            states.push(scaled);
        }
        let alpha = candle_nn::ops::softmax_last_dim(&Tensor::cat(&scores, D::Minus1)?)?;
        let mut mix = f.zeros_like()?;
        for (i, state) in states.into_iter().enumerate() {
            mix = (mix + state.broadcast_mul(&alpha.narrow(D::Minus1, i, 1)?)?)?;
        }
        let input = norm(&f, Some(&self.norm), eps)?;
        let beta = (project(&input, &self.gate)?.broadcast_add(&self.bias)?.tanh()? * 0.40)?;
        let mixed = (&f + beta.broadcast_mul(&(mix - &f)?)?)?;
        Ok(mixed.broadcast_mul(&(reference / rms(&mixed)?)?)?.to_dtype(x.dtype())?)
    }
}
