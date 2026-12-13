//! Cortex's recurrent Gemma decoder (basal-engine 3.0.5, varloop.py and varloop_graph.py).

use std::path::Path;

use anyhow::{ensure, Context, Result};
use basal_core::architecture::GemmaConfig;
use basal_core::calibration::VarLoopPoint;
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Tensor, D};
use serde::Deserialize;

use super::{linear, norm, GemmaBackend, Kv};

mod compact;
pub(super) use compact::Workset;
use compact::{Runtime, Selection};

#[derive(Deserialize)]
struct Config {
    arch: String,
    n_prelude: usize,
    n_block2: usize,
    n_block3: usize,
    n_coda: usize,
    gate_rank: usize,
    default_passes: usize,
    max_passes: usize,
    use_pass_embed: bool,
    rms_eps: f64,
    default_exit_tau: f64,
}

#[derive(Deserialize)]
struct ProbeConfig {
    hidden_size: usize,
    bottleneck: usize,
    eps: f64,
    exit_after_pass: usize,
    pre_coda: bool,
}

#[derive(Deserialize)]
struct LoraConfig {
    rank: usize,
    alpha: f64,
    rslora: bool,
    core_start: usize,
    core_end: usize,
    num_modules: usize,
}

fn metadata<T: serde::de::DeserializeOwned>(dir: &Path, file: &str) -> Result<T> {
    let input = std::fs::File::open(dir.join(file)).with_context(|| format!("opening Cortex {file}"))?;
    ensure!(input.metadata()?.len() <= 1 << 20, "{file} exceeds 1 MiB");
    serde_json::from_reader(input).with_context(|| format!("parsing Cortex {file}"))
}

struct Sidecar<'a> {
    file: &'static str,
    tensors: MmapedSafetensors,
    device: &'a Device,
}

impl<'a> Sidecar<'a> {
    fn open(dir: &Path, file: &'static str, device: &'a Device, count: usize) -> Result<Self> {
        // SAFETY: like the decoder shards these files remain immutable while mapped. The mapping is owned
        // locally during synchronous loading and no borrowed views escape into the model or its forks.
        let tensors = unsafe { MmapedSafetensors::new(dir.join(file)) }.with_context(|| format!("mapping {file}"))?;
        ensure!(tensors.tensors().len() == count, "{file}: expected {count} tensors");
        Ok(Self { file, tensors, device })
    }

    fn load(&self, name: &str, shape: &[usize], dtype: DType) -> Result<Tensor> {
        let view = self.tensors.get(name).with_context(|| format!("{}: missing {name}", self.file))?;
        ensure!(view.shape() == shape, "{}: {name} has shape {:?}, expected {shape:?}", self.file, view.shape());
        ensure!(
            matches!(view.dtype(), safetensors::Dtype::BF16 | safetensors::Dtype::F32),
            "{}: unsupported {name} dtype {:?}",
            self.file,
            view.dtype()
        );
        Ok(self.tensors.load(name, self.device)?.to_dtype(dtype)?)
    }
}

/// The probe reads only the last token, after the first core pass and before any coda layers.
struct Probe {
    weight: Tensor,
    fc1: Tensor,
    fc2: Tensor,
    bias: Tensor,
    eps: f64,
}

impl Probe {
    fn load(dir: &Path, h: usize, dev: &Device) -> Result<Self> {
        let cfg: ProbeConfig = metadata(dir, "core_gate_head.json")?;
        let r = cfg.bottleneck;
        ensure!(
            cfg.hidden_size == h
                && (1..=h).contains(&r)
                && cfg.eps.is_finite()
                && cfg.eps > 0.0
                && cfg.exit_after_pass == 1
                && cfg.pre_coda,
            "core_gate_head.json: expected a pre-coda pass-1 probe for hidden size {h}"
        );
        let probe = Sidecar::open(dir, "core_gate_head.safetensors", dev, 4)?;
        Ok(Self {
            weight: probe.load("norm.weight", &[h], DType::F32)?,
            fc1: probe.load("fc1.weight", &[r, h], DType::F32)?,
            fc2: probe.load("fc2.weight", &[1, r], DType::F32)?,
            bias: probe.load("fc2.bias", &[1], DType::F32)?,
            eps: cfg.eps,
        })
    }

    fn probability(&self, x: &Tensor) -> Result<f32> {
        let (_, n, h) = x.dims3()?;
        let last = x.narrow(1, n - 1, 1)?.reshape((1, h))?.to_dtype(DType::F32)?;
        let input = norm(&last, Some(&self.weight), self.eps)?;
        let logits = linear(&linear(&input, &self.fc1)?.silu()?, &self.fc2)?.broadcast_add(&self.bias)?;
        Ok(candle_nn::ops::sigmoid(&logits)?.reshape(())?.to_scalar()?)
    }
}

pub(super) struct Lora {
    a: Tensor,
    b: Tensor,
    scale: f64,
}

impl Lora {
    pub(super) fn apply(&self, x: &Tensor, base: Tensor) -> Result<Tensor> {
        let delta = (linear(&linear(x, &self.a)?, &self.b)?.to_dtype(DType::F32)? * self.scale)?.to_dtype(x.dtype())?;
        Ok((base + delta)?)
    }
}

pub(super) struct Adapters {
    pub(super) q: Lora,
    pub(super) k: Lora,
    pub(super) v: Option<Lora>,
    pub(super) o: Lora,
    pub(super) gate: Lora,
    pub(super) up: Lora,
    pub(super) down: Lora,
}

struct Channel {
    proj: Tensor,
    memory_proj: Option<Tensor>,
    keep: Tensor,
    gain: Tensor,
}

struct CoreLayer {
    q: Channel,
    k: Channel,
    v: Channel,
    mlp: Channel,
    adapters: Adapters,
}

pub(super) struct VarLoop {
    config: Config,
    runtime: Runtime,
    passes: usize,
    exit_tau: Option<f64>,
    contrast_omega: f64,
    probe: Option<Probe>,
    recurrent: Option<RecurrentWeights>,
}

/// Pass one uses only the decoder. Keep the gates and LoRA off the device in single-pass mode.
struct RecurrentWeights {
    pass_embed: Tensor,
    readers: Tensor,
    layers: Vec<CoreLayer>,
}

impl VarLoop {
    pub(super) fn load(
        dir: &Path,
        cfg: &GemmaConfig,
        dtype: DType,
        dev: &Device,
        point: Option<&VarLoopPoint>,
    ) -> Result<Self> {
        let config: Config = metadata(dir, "varloop.json")?;
        ensure!(
            cfg.per_layer_input == 0 && cfg.layers.iter().all(|l| !l.shared_kv),
            "Cortex does not support shared KV or per-layer embeddings"
        );
        for name in ["v6_controller.safetensors", "v7_controller.safetensors"] {
            ensure!(!dir.join(name).try_exists()?, "unsupported VarLoop controller {name}");
        }
        let h = cfg.hidden;
        let r = config.gate_rank;
        ensure!(
            config.arch == "gemma4"
                && config.default_passes == 2
                && config.max_passes >= 2
                && config.use_pass_embed
                && (1..=h).contains(&r)
                && config.rms_eps.is_finite()
                && config.rms_eps > 0.0
                && (0.0..=1.0).contains(&config.default_exit_tau),
            "varloop.json: expected adaptive two-pass Gemma 4 with pass embeddings and a valid exit threshold"
        );
        let (passes, exit_tau, contrast_omega) = match point {
            Some(p) => {
                (usize::try_from(p.passes).context("VarLoop pass count overflow")?, p.exit_tau, p.contrast_omega)
            }
            None => (config.default_passes, Some(config.default_exit_tau), 0.0),
        };
        ensure!(
            (1..=4).contains(&passes) && passes <= config.max_passes,
            "VarLoop passes {passes} outside 1..={}",
            config.max_passes.min(4)
        );
        ensure!(exit_tau.is_none_or(|tau| (0.0..=1.0).contains(&tau)), "VarLoop exit threshold outside [0, 1]");
        ensure!(contrast_omega.is_finite() && contrast_omega >= 0.0, "invalid VarLoop contrast strength");
        let blocks = [config.n_prelude, config.n_block2, config.n_block3, config.n_coda];
        ensure!(
            blocks[1..].iter().all(|&n| n > 0)
                && blocks.into_iter().try_fold(0usize, usize::checked_add) == Some(cfg.layers.len()),
            "varloop.json: invalid prelude, core or coda depths"
        );
        let runtime = if passes > 1 { Runtime::load(dir, cfg)? } else { Runtime::default() };
        // A single pass still reports the requested operating point, but never evaluates the probe or LoopCD.
        let probe = (passes > 1 && exit_tau.is_some()).then(|| Probe::load(dir, h, dev)).transpose()?;
        let recurrent = (passes > 1).then(|| RecurrentWeights::load(dir, &config, cfg, dtype, dev)).transpose()?;
        Ok(Self { config, runtime, passes, exit_tau, contrast_omega, probe, recurrent })
    }
}

impl RecurrentWeights {
    fn load(dir: &Path, config: &Config, cfg: &GemmaConfig, dtype: DType, dev: &Device) -> Result<Self> {
        let h = cfg.hidden;
        let r = config.gate_rank;
        let core = config.n_prelude..cfg.layers.len() - config.n_coda;
        let lora: LoraConfig = metadata(dir, "pass2_lora.json")?;
        let modules = cfg.layers[core.clone()].iter().map(|l| if l.key_equals_value { 6 } else { 7 }).sum::<usize>();
        ensure!(
            (lora.core_start..lora.core_end) == core
                && lora.num_modules == modules
                && (1..=h).contains(&lora.rank)
                && lora.alpha.is_finite(),
            "pass2_lora.json: expected all {modules} projections of core layers {core:?}"
        );
        let rank = lora.rank as f64;
        let scale = lora.alpha / if lora.rslora { rank.sqrt() } else { rank };
        let gates = Sidecar::open(dir, "varloop_gates.safetensors", dev, 16 * core.len() + 1)?;
        let weights = Sidecar::open(dir, "pass2_lora.safetensors", dev, 2 * modules)?;
        // Index zero is unused. Pass one starts directly at the prelude anchor.
        let pass_embed = gates.load("pass_embed", &[config.max_passes, h], dtype)?;
        let mut readers = Vec::with_capacity(4 * core.len());
        let mut layers = Vec::with_capacity(core.len());
        for (j, i) in core.enumerate() {
            let mut channel = |name: &str| -> Result<Channel> {
                let prefix = format!("{j}.{name}");
                readers.push(gates.load(&format!("{prefix}.reader"), &[h], DType::F32)?);
                let proj = gates.load(&format!("{prefix}.proj.weight"), &[r, 2 * h], dtype)?;
                // CUDA matmul needs contiguous rows, including the two separate Q/K/V projections.
                let (proj, memory_proj) = if name == "mlp" {
                    (proj, None)
                } else {
                    (proj.narrow(1, 0, h)?.contiguous()?, Some(proj.narrow(1, h, h)?.contiguous()?))
                };
                Ok(Channel {
                    proj,
                    memory_proj,
                    keep: gates.load(&format!("{prefix}.keep.weight"), &[h, r], dtype)?,
                    gain: gates.load(&format!("{prefix}.gain.weight"), &[h, r], dtype)?,
                })
            };
            let adapter = |name: &str, input, output| -> Result<Lora> {
                let prefix = format!("core.{i}.{name}_proj");
                Ok(Lora {
                    a: weights.load(&format!("{prefix}.lora_A"), &[lora.rank, input], dtype)?,
                    b: weights.load(&format!("{prefix}.lora_B"), &[output, lora.rank], dtype)?,
                    scale,
                })
            };
            let layer = &cfg.layers[i];
            let qd = layer.heads * layer.head_dim;
            let kvd = layer.kv_heads * layer.head_dim;
            layers.push(CoreLayer {
                q: channel("q")?,
                k: channel("k")?,
                v: channel("v")?,
                mlp: channel("mlp")?,
                adapters: Adapters {
                    q: adapter("self_attn.q", h, qd)?,
                    k: adapter("self_attn.k", h, kvd)?,
                    v: if layer.key_equals_value { None } else { Some(adapter("self_attn.v", h, kvd)?) },
                    o: adapter("self_attn.o", qd, h)?,
                    gate: adapter("mlp.gate", h, layer.intermediate)?,
                    up: adapter("mlp.up", h, layer.intermediate)?,
                    down: adapter("mlp.down", layer.intermediate, h)?,
                },
            });
        }
        let readers = Tensor::stack(&readers, 0)?;
        dev.synchronize()?;
        Ok(Self { pass_embed, readers, layers })
    }
}

impl VarLoop {
    pub(super) fn describe(&self) -> serde_json::Value {
        let mut description = serde_json::json!({
            "passes":self.passes,
            "exit_tau": self.exit_tau,
            "gate":self.probe.as_ref().map(|_| "pre-coda"),
            "pass2_lora":self.passes > 1,
            "workset":self.runtime.workset,
            "workset_min_len":self.runtime.workset_min_len,
            "p1_conf_guard":self.runtime.p1_conf_guard,
            "postcoda_clean_cd":self.runtime.postcoda_clean_cd,
        });
        if self.contrast_omega > 0.0 {
            description["contrast_omega"] = self.contrast_omega.into();
        }
        description
    }

    fn coda(
        &self,
        backend: &GemmaBackend,
        x: Tensor,
        mut layer: impl FnMut(usize, Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let end = backend.cfg.layers.len();
        let hidden = (end - self.config.n_coda..end).try_fold(x, |h, i| layer(i, h))?;
        let last = hidden.narrow(1, hidden.dim(1)? - 1, 1)?.squeeze(1)?;
        backend.decoder_norm(&last, backend.weights.get().norm.as_ref(), backend.cfg.rms_eps)
    }

    /// The caller supplies one whole, unpadded prompt. Only Compact's workset carries K/V between passes.
    pub(super) fn forward(
        &self,
        backend: &GemmaBackend,
        x: Tensor,
        codes: &[u32],
        mut layer: impl FnMut(usize, Tensor, Option<&Feedback<'_>>, Option<&mut Workset>) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let start = self.config.n_prelude;
        let mid = start + self.config.n_block2;
        let end = mid + self.config.n_block3;
        let Some(weights) = &self.recurrent else {
            let state = (0..end).try_fold(x, |h, i| layer(i, h, None, None))?;
            return self.coda(backend, state, |i, h| layer(i, h, None, None));
        };
        let mut workset = self.runtime.workset(&backend.cfg, start..end, x.dim(1)?);
        let anchor = (0..start).try_fold(x, |h, i| layer(i, h, None, None))?;
        let mut block2 = (start..mid).try_fold(anchor.clone(), |h, i| layer(i, h, None, workset.as_mut()))?;
        let mut state = (mid..end).try_fold(block2.clone(), |h, i| layer(i, h, None, workset.as_mut()))?;
        let p_gate = if let (Some(probe), Some(tau)) = (&self.probe, self.exit_tau) {
            let p = probe.probability(&state)?;
            // needs_deep compares in FP32. A NaN probability cannot trigger an early exit.
            if p >= tau as f32 {
                drop((workset, block2, anchor));
                return self.coda(backend, state, |i, h| layer(i, h, None, None));
            }
            Some(p)
        } else {
            None
        };
        // Compact's confidence guard applies even when the pre-coda probe is disabled.
        let p1_coda = if self.runtime.p1_conf_guard > 0.0 || self.runtime.postcoda_clean_cd > 0.0 {
            let h = self.coda(backend, state.clone(), |i, h| layer(i, h, None, None))?;
            if self.runtime.p1_conf_guard > 0.0 {
                let logits = backend.code_logits(&h, codes)?;
                let confidence: f32 = candle_nn::ops::softmax_last_dim(&logits)?.max_all()?.to_scalar()?;
                if confidence >= self.runtime.p1_conf_guard {
                    return Ok(h);
                }
            }
            Some(h)
        } else {
            None
        };
        let p1_core = (self.contrast_omega > 0.0).then(|| state.clone());
        let eps = self.config.rms_eps;
        let scale = 1.0 / (anchor.dim(D::Minus1)? as f64).sqrt();
        let scores = |v: &Tensor| -> Result<Tensor> { Ok((linear(v, &weights.readers)? * scale)?) };
        for pass in 1..self.passes {
            let has_next_pass = pass + 1 < self.passes;
            let selection = workset.as_mut().map(|w| w.select(has_next_pass)).transpose()?;
            let select = |x: &Tensor| -> Result<Tensor> {
                match &selection {
                    Some(s) => s.gather(x),
                    None => Ok(x.clone()),
                }
            };
            // Feedback uses the previous pass's block outputs and the unmodified prelude.
            // The pass embedding is added only after computing both deltas.
            let anchor = select(&anchor)?;
            let b2 = select(&block2)?;
            let v2 = norm(&(&b2 - &anchor)?, None, eps)?.to_dtype(DType::F32)?;
            let v3 = norm(&(select(&state)? - b2)?, None, eps)?.to_dtype(DType::F32)?;
            let logits = Tensor::stack(&[scores(&v2)?, scores(&v3)?], 3)?;
            let beta = candle_nn::ops::softmax_last_dim(&logits)?.to_dtype(anchor.dtype())?.to_dtype(DType::F32)?;
            let mut h = anchor.broadcast_add(&weights.pass_embed.narrow(0, pass, 1)?)?;
            for (j, core) in weights.layers.iter().enumerate() {
                let feedback = Feedback {
                    core,
                    v2: &v2,
                    v3: &v3,
                    beta: beta.narrow(2, 4 * j, 4)?,
                    eps,
                    selection: selection.as_ref().map(|s| (s, j)),
                };
                h = layer(start + j, h, Some(&feedback), workset.as_mut())?;
                if has_next_pass && j + 1 == self.config.n_block2 {
                    block2 = match &selection {
                        Some(s) => s.merge(&block2, &h)?,
                        None => h.clone(),
                    };
                }
            }
            state = match selection {
                Some(s) => s.merge(&state, &h)?,
                None => h,
            };
        }
        drop((workset, block2, anchor));
        if let Some(first) = p1_core {
            // LoopCD covers the full prompt, including tokens that left the workset before the last pass.
            let delta = (&state - first)?;
            let step = match p_gate {
                // Candle casts the scalar to the tensor dtype, as for the adaptive weight in apply_loopcd_hidden.
                Some(p) => (delta * f64::from(self.contrast_omega as f32 * (1.0 - p)))?,
                None => (delta.to_dtype(DType::F32)? * self.contrast_omega)?.to_dtype(state.dtype())?,
            };
            state = (state + step)?;
        }
        let deep = self.coda(backend, state, |i, h| layer(i, h, None, None))?;
        match p1_coda {
            Some(p1) if self.runtime.postcoda_clean_cd > 0.0 => {
                compact::clean_cd(&deep, &p1, self.runtime.postcoda_clean_cd)
            }
            _ => Ok(deep),
        }
    }
}

/// Reader probabilities and normalized block deltas shared across a recurrent layer's four channels.
pub(super) struct Feedback<'a> {
    core: &'a CoreLayer,
    v2: &'a Tensor,
    v3: &'a Tensor,
    beta: Tensor,
    selection: Option<(&'a Selection, usize)>,
    eps: f64,
}

impl Feedback<'_> {
    pub(super) fn positions(&self) -> Option<&[u32]> {
        self.selection.map(|(s, _)| s.positions.as_slice())
    }

    pub(super) fn starts_workset(&self) -> bool {
        matches!(self.selection, Some((_, 0)))
    }

    pub(super) fn adapters(&self) -> &Adapters {
        &self.core.adapters
    }

    fn mix(&self, x: &Tensor, unit: &Tensor, channel: &Channel, index: usize) -> Result<Tensor> {
        let dtype = x.dtype();
        let beta = self.beta.narrow(2, index, 1)?.squeeze(2)?;
        let memory = (self.v2.broadcast_mul(&beta.narrow(2, 0, 1)?)?
            + self.v3.broadcast_mul(&beta.narrow(2, 1, 1)?)?)?
        .to_dtype(dtype)?;
        let m_unit = norm(&memory, None, self.eps)?;
        // The attention gates round two separate projections before adding. The MLP gate has one wider product.
        let z = match &channel.memory_proj {
            Some(w) => (linear(unit, &channel.proj)? + linear(&m_unit, w)?)?,
            None => linear(&Tensor::cat(&[unit, &m_unit], 2)?, &channel.proj)?,
        };
        let coefficient = |w| -> Result<Tensor> {
            Ok(linear(&z, w)?.to_dtype(DType::F32)?.tanh()?.to_dtype(dtype)?.to_dtype(DType::F32)?)
        };
        let keep = (1.0 - coefficient(&channel.keep)?)?;
        let gain = coefficient(&channel.gain)?;
        Ok(((keep * x.to_dtype(DType::F32)?)? + (gain * memory.to_dtype(DType::F32)?)?)?.to_dtype(dtype)?)
    }

    pub(super) fn qkv(&self, x: &Tensor) -> Result<[Tensor; 3]> {
        let unit = norm(x, None, self.eps)?;
        Ok([
            self.mix(x, &unit, &self.core.q, 0)?,
            self.mix(x, &unit, &self.core.k, 1)?,
            self.mix(x, &unit, &self.core.v, 2)?,
        ])
    }

    pub(super) fn feedforward(&self, x: &Tensor) -> Result<Tensor> {
        self.mix(x, &norm(x, None, self.eps)?, &self.core.mlp, 3)
    }
}
