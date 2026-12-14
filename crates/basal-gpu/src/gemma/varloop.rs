//! Cortex's adaptive two-pass Gemma decoder (varloop.py and varloop_graph_compact.py).

use std::path::Path;

use anyhow::{ensure, Context, Result};
use basal_core::architecture::GemmaConfig;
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
    default_exit_tau: f32,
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
    probe: Probe,
    pass_embed: Tensor,
    readers: Tensor,
    layers: Vec<CoreLayer>,
}

impl VarLoop {
    pub(super) fn load(dir: &Path, cfg: &GemmaConfig, dtype: DType, dev: &Device) -> Result<Self> {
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
        let blocks = [config.n_prelude, config.n_block2, config.n_block3, config.n_coda];
        ensure!(
            blocks[1..].iter().all(|&n| n > 0)
                && blocks.into_iter().try_fold(0usize, usize::checked_add) == Some(cfg.layers.len()),
            "varloop.json: invalid prelude, core or coda depths"
        );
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
        let runtime = Runtime::load(dir, cfg)?;
        let probe = Probe::load(dir, h, dev)?;
        let gates = Sidecar::open(dir, "varloop_gates.safetensors", dev, 16 * core.len() + 1)?;
        let weights = Sidecar::open(dir, "pass2_lora.safetensors", dev, 2 * modules)?;
        // Index zero is unused. Pass one starts directly at the prelude anchor.
        let pass_embed = gates.load("pass_embed", &[config.max_passes, h], dtype)?.narrow(0, 1, 1)?;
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
        Ok(Self { config, runtime, probe, pass_embed, readers, layers })
    }

    pub(super) fn describe(&self) -> serde_json::Value {
        serde_json::json!({
            "passes":self.config.default_passes,
            "exit_tau": self.config.default_exit_tau,
            "gate":"pre-coda",
            "pass2_lora":true,
            "workset":self.runtime.workset,
            "workset_min_len":self.runtime.workset_min_len,
            "p1_conf_guard":self.runtime.p1_conf_guard,
            "postcoda_clean_cd":self.runtime.postcoda_clean_cd,
        })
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
        let mut workset = self.runtime.workset(&backend.cfg, start..end, x.dim(1)?);
        let anchor = (0..start).try_fold(x, |h, i| layer(i, h, None, None))?;
        let b2 = (start..mid).try_fold(anchor.clone(), |h, i| layer(i, h, None, workset.as_mut()))?;
        let first = (mid..end).try_fold(b2.clone(), |h, i| layer(i, h, None, workset.as_mut()))?;
        // As in needs_deep, a NaN probability cannot trigger an early exit.
        if self.probe.probability(&first)? >= self.config.default_exit_tau {
            drop((workset, anchor, b2));
            return self.coda(backend, first, |i, h| layer(i, h, None, None));
        }
        let reference = if self.runtime.p1_conf_guard > 0.0 || self.runtime.postcoda_clean_cd > 0.0 {
            let h = self.coda(backend, first.clone(), |i, h| layer(i, h, None, None))?;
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
        // A full second pass consumes all three states. Only WorkSet needs the original
        // core output again, to restore the positions it did not revisit.
        let (anchor, b2, last, mut restore) = match workset {
            Some(ws) => {
                let s = ws.select()?;
                (s.gather(anchor)?, s.gather(b2)?, s.gather(first.clone())?, Some((s, first)))
            }
            None => (anchor, b2, first, None),
        };
        let eps = self.config.rms_eps;
        let v2 = norm(&(&b2 - &anchor)?, None, eps)?.to_dtype(DType::F32)?;
        let v3 = norm(&(last - b2)?, None, eps)?.to_dtype(DType::F32)?;
        let scale = 1.0 / (anchor.dim(D::Minus1)? as f64).sqrt();
        let scores = |v| -> Result<Tensor> { Ok((linear(v, &self.readers)? * scale)?) };
        let logits = Tensor::stack(&[scores(&v2)?, scores(&v3)?], 3)?;
        let beta = candle_nn::ops::softmax_last_dim(&logits)?.to_dtype(anchor.dtype())?.to_dtype(DType::F32)?;
        let mut h = anchor.broadcast_add(&self.pass_embed)?;
        drop((anchor, logits));
        for (j, core) in self.layers.iter().enumerate() {
            let feedback = Feedback {
                core,
                v2: &v2,
                v3: &v3,
                beta: beta.narrow(2, 4 * j, 4)?,
                eps,
                selection: restore.as_mut().map(|(s, _)| s.next_layer()).transpose()?,
            };
            h = layer(start + j, h, Some(&feedback), None)?;
        }
        drop((v2, v3, beta));
        if let Some((s, first)) = restore {
            s.replace(&first, &h)?;
            h = first;
        }
        let deep = self.coda(backend, h, |i, h| layer(i, h, None, None))?;
        match reference {
            Some(p1) if self.runtime.postcoda_clean_cd > 0.0 => {
                compact::clean_cd(&deep, &p1, self.runtime.postcoda_clean_cd)
            }
            _ => Ok(deep),
        }
    }
}

/// Reader probabilities and normalized block deltas are shared across the four channels of one second-pass layer.
pub(super) struct Feedback<'a> {
    core: &'a CoreLayer,
    v2: &'a Tensor,
    v3: &'a Tensor,
    beta: Tensor,
    selection: Option<(&'a Selection, Kv)>,
    eps: f64,
}

impl Feedback<'_> {
    pub(super) fn positions(&self) -> Option<&[u32]> {
        self.selection.as_ref().map(|(s, _)| s.positions.as_slice())
    }

    pub(super) fn update_kv(&self, kv: Kv) -> Result<Kv> {
        match &self.selection {
            Some((s, old)) => {
                s.replace(&old.k, &kv.k)?;
                s.replace(&old.v, &kv.v)?;
                Ok(old.clone())
            }
            None => Ok(kv),
        }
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

    pub(super) fn qkv(&self, x: &Tensor, normalize: impl Fn(&Tensor) -> Result<Tensor>) -> Result<[Tensor; 3]> {
        let unit = norm(x, None, self.eps)?;
        // Release each full-length mix once its normalized projection input is ready.
        let input = |channel, i| normalize(&self.mix(x, &unit, channel, i)?);
        Ok([input(&self.core.q, 0)?, input(&self.core.k, 1)?, input(&self.core.v, 2)?])
    }

    pub(super) fn feedforward(&self, x: &Tensor) -> Result<Tensor> {
        self.mix(x, &norm(x, None, self.eps)?, &self.core.mlp, 3)
    }
}
