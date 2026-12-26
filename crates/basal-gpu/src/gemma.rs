//! Gemma 4 / Gemma 4 Unified typed readout, ported from Transformers 5.17.0 (Apache-2.0).
//! Separate prompts and bounded query tiles avoid relying on Llama trie kernels or a batch-dependent mask.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use basal_core::architecture::{GemmaConfig, GemmaLayerConfig};
use basal_core::execution::{BackgroundSupport, ExecutionError, StopToken, WorkClass};
use basal_core::gate::Gate;
use basal_core::manifest::TwoWay;
use basal_core::pack::Packed;
use basal_core::Backend;
use candle_core::{DType, Device, Tensor, D};
use serde_json::{json, Value};

#[cfg(feature = "cuda")]
use crate::gemma_ops::{attention_pack, short_omni_shape, Pack};
use crate::plan::{GemmaOps, MetalPath};
use crate::{GateOwners, Lineage, OnStage, Precision, Readout, StageGates};

#[cfg(feature = "cuda")]
mod fp8;
mod moe;
mod offload;
mod packed;
mod varloop;
use varloop::{LayerUpdate, Projection};
#[cfg(feature = "cuda")]
mod w8a16;

enum Placement {
    Standard { media: bool, host_layers: usize },
    Offloaded { w8a16: bool },
}

struct Layer {
    moe: Option<moe::Moe>,
    input_norm: Tensor,
    post_attn_norm: Tensor,
    pre_mlp_norm: Tensor,
    post_mlp_norm: Tensor,
    scalar: Tensor,
    q: packed::Matrix,
    q_norm: Tensor,
    k: Option<packed::Matrix>,
    k_norm: Option<Tensor>,
    v: Option<packed::Matrix>,
    o: packed::Matrix,
    gate: packed::Matrix,
    up: packed::Matrix,
    down: packed::Matrix,
    ple_gate: Option<Tensor>,
    ple_projection: Option<Tensor>,
    ple_norm: Option<Tensor>,
    head_map: Tensor,
}

#[cfg(feature = "cuda")]
impl Layer {
    fn projections(&self) -> impl Iterator<Item = &packed::Matrix> {
        [&self.q, &self.o, &self.gate, &self.up, &self.down].into_iter().chain(self.k.iter()).chain(self.v.iter())
    }
}

struct Weights {
    varloop: Option<varloop::VarLoop>,
    u1_host_mlp_layers: Vec<usize>,
    #[cfg(feature = "cuda")]
    empty_mask_group: Tensor,
    embed: Option<packed::Embedding>,
    norm: Option<Tensor>,
    unit_norm: Tensor,
    layers: Vec<Layer>,
    ple_embed: Option<packed::Embedding>,
    ple_projection: Option<Tensor>,
    ple_norm: Option<Tensor>,
    w8a16: bool,
    encoders: Option<crate::gemma_encoders::Encoders>,
    #[cfg(feature = "cuda")]
    lt: Option<Arc<crate::cublaslt::Lt>>,
}

#[derive(Clone)]
struct Kv {
    k: Tensor,
    v: Tensor,
    start: usize,
}

impl Kv {
    // The global cache belongs to one unpadded document. Append only the new rows
    // and expose just the written prefix to attention and to layers sharing this KV.
    fn append_document(
        cache: &mut Option<Self>,
        key: &Tensor,
        value: &Tensor,
        offset: usize,
        total: usize,
    ) -> Result<Self> {
        let (_, n, heads, dim) = key.dims4()?;
        let end = offset + n;
        let buffer = |x: &Tensor, rows| Tensor::zeros((1, rows, heads, dim), x.dtype(), x.device());
        if offset == 0 {
            // Delay full allocation until the document grows past the initial KV capacity.
            let rows = total.min(GemmaBackend::OMNI_INITIAL_KV);
            *cache = Some(Self { k: buffer(key, rows)?, v: buffer(value, rows)?, start: 0 });
        }
        let storage = cache.as_mut().context("missing global Omni document cache")?;
        if end > storage.k.dim(1)? {
            // Grow once, releasing the old K before allocating the full V.
            for prefix in [&mut storage.k, &mut storage.v] {
                let full = buffer(prefix, total)?;
                full.slice_set(&prefix.narrow(1, 0, offset)?, 1, 0)?;
                *prefix = full;
            }
        }
        storage.k.slice_set(key, 1, offset)?;
        storage.v.slice_set(value, 1, offset)?;
        Ok(Self { k: storage.k.narrow(1, 0, end)?, v: storage.v.narrow(1, 0, end)?, start: 0 })
    }
}

// Keep each four-query group together when changing between token-major
// and KV-major layout. The single-token transpose is only a view.
fn mini_heads(x: &Tensor, dt: DType) -> candle_core::Result<Tensor> {
    #[cfg(target_os = "macos")]
    if dt == DType::F16 && x.dtype() == dt && x.is_contiguous() && x.layout().start_offset().is_multiple_of(8) {
        let (a, b, width) = x.dims3()?;
        if a > 1 && b > 1 && matches!(width, 256 | 512 | 1024 | 2048) {
            return x.apply_op1_no_bwd(&crate::fused::MiniHeads);
        }
    }
    x.transpose(0, 1)?.to_dtype(dt)?.contiguous()
}

// Head-major K/V for the final Mini query. Each of the two kinds of
// attention keeps only its latest producer for the rest of this prompt.
struct ReadoutKv {
    source: usize,
    key: Tensor,
    value: Tensor,
}

impl ReadoutKv {
    fn attend(slot: &mut Option<Self>, q: &Tensor, kv: &Kv, c: &GemmaLayerConfig, window: usize) -> Result<Tensor> {
        if slot.as_ref().is_none_or(|r| r.source != c.kv_source) {
            // The unpadded query is the last token. Its entire visible range
            // is a suffix of the source, even on a continuation chunk.
            let keys = kv.k.dim(1)?;
            let len = if c.sliding { keys.min(window) } else { keys };
            let prepare = |x: &Tensor| mini_heads(&x.narrow(1, keys - len, len)?.squeeze(0)?, x.dtype());
            *slot = Some(Self { source: c.kv_source, key: prepare(&kv.k)?, value: prepare(&kv.v)? });
        }
        let r = slot.as_ref().context("missing Mini readout KV")?;
        let scores = q.reshape((2, 4, c.head_dim))?.matmul(&r.key.transpose(1, 2)?)?;
        let probs = scores.apply_op1_no_bwd(&crate::fused::MiniSoftmax(None))?;
        Ok(probs.matmul(&r.value)?.reshape((1, 1, 8 * c.head_dim))?)
    }
}

pub struct GemmaBackend {
    pub(crate) dev: Device,
    /// The GPU ordinal `dev` was opened with ([`crate::gpu_device`]).
    pub(crate) device: usize,
    cfg: GemmaConfig,
    two_way: Option<TwoWay>,
    host_layers: usize,
    chunk_long: bool,
    packed_experts: bool,
    weights: Arc<OnStage<Weights>>,
    /// Only the controller owns following stages; their helpers use their local weights and device.
    following: Vec<GemmaBackend>,
    range: Range<usize>,
    lineage: Lineage,
    transfers: Option<Arc<crate::TransferStats>>,
    precision: Precision,
    attention_dtype: DType,
    ops: GemmaOps,
    metal_readout: Option<MetalPath>,
    readout: Readout,
    gate: Option<(Arc<Gate>, WorkClass)>,
    /// Stop token of background work (the controller's; following stages are driven by it).
    stop: Option<StopToken>,
    pub load_s: f64,
    processor: Option<Arc<basal_core::media::Processor>>,
    media_slot: Option<OnStage<Vec<(basal_core::media::Kind, Tensor)>>>,
}

struct MediaSpan {
    start: usize,
    features: Tensor,
}
struct MediaPrompt {
    spans: Vec<MediaSpan>,
    groups: Vec<Option<usize>>,
}

#[derive(Clone, Copy, Default)]
struct Prompt<'a> {
    media: Option<&'a MediaPrompt>,
    two_way: bool,
    codes: &'a [u32],
    padding: Option<&'a Tensor>,
    total_tokens: usize,
}

struct AttentionMask<'a> {
    /// Only the last live token in each row queries the full KV tensors.
    last_only: bool,
    two_way: bool,
    positions: Option<&'a [u32]>,
    /// For last-only sliding attention this also masks keys before each row's window.
    padding: Option<&'a Tensor>,
    groups: &'a [Option<usize>],
    #[cfg(feature = "cuda")]
    device_groups: &'a Tensor,
    #[cfg(feature = "cuda")]
    has_image_groups: bool,
}

struct Rotary {
    head_dim: usize,
    theta: f64,
    fraction: f64,
    cos: Tensor,
    sin: Tensor,
}

const QUERY_TILE: usize = 512;

/// Gemma RMSNorm has direct weights, with multiplication in FP32 before the cast (no +1 offset).
pub(crate) fn norm(x: &Tensor, weight: Option<&Tensor>, eps: f64) -> Result<Tensor> {
    let dtype = x.dtype();
    let f = x.to_dtype(DType::F32)?;
    // Apply the affine weight in FP32 before the model-dtype cast. The fused RMS reduction
    // changes rounding, so this numerical candidate requires upstream FP32 quality validation.
    if x.device().is_cuda() {
        if let Some(w) = weight {
            return Ok(
                candle_nn::ops::rms_norm(&f.contiguous()?, &w.to_dtype(DType::F32)?, eps as f32)?.to_dtype(dtype)?
            );
        }
    }
    let scale = (f.sqr()?.mean_keepdim(D::Minus1)? + eps)?.powf(-0.5)?;
    let mut out = f.broadcast_mul(&scale)?;
    if let Some(w) = weight {
        out = out.broadcast_mul(&w.to_dtype(DType::F32)?)?;
    }
    Ok(out.to_dtype(dtype)?)
}

pub(crate) fn linear(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let d = x.dim(D::Minus1)?;
    let mut shape = x.dims().to_vec();
    let rows = x.elem_count() / d;
    let out = x.reshape((rows, d))?.matmul(&w.to_dtype(x.dtype())?.t()?)?;
    *shape.last_mut().context("linear input shape")? = w.dim(0)?;
    Ok(out.reshape(shape)?)
}

/// Scalar embedding scales are buffers in the model dtype, unlike ordinary affine coefficients.
fn rounded(value: f64, dtype: DType) -> f64 {
    match dtype {
        DType::BF16 => f64::from(half::bf16::from_f64(value).to_f32()),
        DType::F16 => f64::from(half::f16::from_f64(value).to_f32()),
        _ => f64::from(value as f32),
    }
}

impl GemmaBackend {
    #[expect(
        clippy::too_many_arguments,
        reason = "Gemma placement, precision and the validated Cortex operating point"
    )]
    pub fn load(
        dir: &std::path::Path,
        cfg: &GemmaConfig,
        precision: Precision,
        readout: Readout,
        device: usize,
        media: bool,
        host_layers: usize,
        point: Option<&basal_core::calibration::VarLoopPoint>,
    ) -> Result<Self> {
        Self::load_single(dir, cfg, precision, readout, device, Placement::Standard { media, host_layers }, point)
    }

    /// Single-GPU Omni text inference with checkpoint-backed token, code and PLE rows.
    /// Checkpoint shards must stay immutable throughout the backend's lifetime.
    pub(crate) fn load_offloaded(
        dir: &std::path::Path,
        cfg: &GemmaConfig,
        precision: Precision,
        readout: Readout,
        device: usize,
        w8a16: bool,
    ) -> Result<Self> {
        ensure!(!cfg.text_only, "table offload requires a Gemma Omni checkpoint");
        if w8a16 {
            ensure!((cfg.hidden, cfg.layers.len()) == (2560, 42), "W8A16 requires Gemma Omni mini");
            ensure!(precision == Precision::Bf16, "W8A16 requires BF16 precision");
        }
        Self::load_single(dir, cfg, precision, readout, device, Placement::Offloaded { w8a16 }, None)
    }

    fn load_single(
        dir: &std::path::Path,
        cfg: &GemmaConfig,
        precision: Precision,
        readout: Readout,
        device: usize,
        placement: Placement,
        point: Option<&basal_core::calibration::VarLoopPoint>,
    ) -> Result<Self> {
        cfg.validate()?;
        let dev = crate::gpu_device(device)?;
        ensure!(dev.is_cuda() || dev.is_metal(), "Gemma 4 requires CUDA or Metal");
        Self::load_on(
            dir,
            cfg,
            precision,
            readout,
            dev,
            device,
            placement,
            point,
            0..cfg.layers.len(),
            Lineage::default(),
        )
    }

    #[expect(clippy::too_many_arguments, reason = "validated per-stage load placement and arithmetic")]
    fn load_on(
        dir: &std::path::Path,
        cfg: &GemmaConfig,
        precision: Precision,
        readout: Readout,
        dev: Device,
        device: usize,
        placement: Placement,
        point: Option<&basal_core::calibration::VarLoopPoint>,
        range: Range<usize>,
        lineage: Lineage,
    ) -> Result<Self> {
        let start = Instant::now();
        let (media, host_layers) = match placement {
            Placement::Standard { media, host_layers } => (media, host_layers),
            Placement::Offloaded { .. } => (false, 0),
        };
        let table_offload = matches!(placement, Placement::Offloaded { .. });
        let w8a16 = matches!(placement, Placement::Offloaded { w8a16: true });
        ensure!(!w8a16 || dev.is_cuda(), "W8A16 requires CUDA");
        #[cfg(feature = "cuda")]
        if w8a16 {
            use candle_core::cuda_backend::WrapErr;
            let (major, minor) = dev.as_cuda_device()?.cuda_stream().context().compute_capability().w()?;
            ensure!(major >= 8, "W8A16 needs CUDA sm80 or newer, found {major}.{minor}");
        }
        ensure!(!(media && cfg.text_only), "Cortex only supports text prompts");
        let two_way = TwoWay::load(dir)?;
        ensure!(
            host_layers == 0 || (two_way.is_some() && host_layers <= cfg.layers.len()),
            "host layers require a two-way Gemma model and cannot exceed its layer count"
        );
        let packed = packed::PackedWeights::open(dir, cfg)?;
        let chunk_long = packed.as_ref().is_some_and(packed::PackedWeights::chunk_long);
        let experts = packed.as_ref().filter(|weights| weights.packed_experts());
        ensure!(!chunk_long || precision == Precision::Bf16, "Max Compact and Expert Compact require BF16");
        ensure!(experts.is_none() || host_layers == 0, "Expert Compact requires all experts on the GPU");
        #[cfg(feature = "cuda")]
        let fp8_layers = fp8::layers(cfg, &dev, two_way.is_some(), precision, host_layers, packed.as_ref())?;
        let varloop = if cfg.text_only {
            Some(varloop::VarLoop::load(dir, cfg, precision.compute(), &dev, point)?)
        } else {
            ensure!(
                !dir.join("varloop.json").try_exists()? && cfg.moe.is_none() && packed.is_none(),
                "VarLoop, MoE and packed weights require a Cortex text checkpoint"
            );
            None
        };
        let processor = if media {
            Some(Arc::new(basal_core::media::Processor::load_with_audio(dir, cfg.unified, cfg.audio.is_some())?))
        } else {
            None
        };
        let paths = basal_core::checkpoint::files(dir)?;
        // SAFETY: checkpoint shards stay immutable. No mapped slice escapes this synchronous load.
        // Offloaded tables retain their own file descriptors for later positional reads.
        let st = unsafe { candle_core::safetensors::MmapedSafetensors::multi(&paths) }
            .context("mapping Gemma checkpoint shards")?;
        let readers = paths.iter().map(|p| crate::TensorReader::open(p)).collect::<Result<Vec<_>>>()?;
        let mut locations = std::collections::HashMap::new();
        for reader in &readers {
            for name in reader.ranges.keys() {
                ensure!(
                    locations.insert(name.as_str(), reader).is_none(),
                    "duplicate tensor {name} across checkpoint shards"
                );
            }
        }
        let memory = crate::GpuMemoryProbe::candle(dev.clone());
        let reader =
            |name: &str| locations.get(name).copied().with_context(|| format!("checkpoint tensor {name} missing"));
        let offload = |name: &str, shape: [usize; 2]| -> Result<packed::Embedding> {
            crate::check(&st, name, &shape)?;
            let table = offload::Table::new(reader(name)?, name, shape, precision.storage())?;
            Ok(packed::Embedding::Offloaded(table))
        };
        // Decoder and media weights load synchronously through the same Fn callback. Reuse its
        // byte buffer rather than faulting in a new allocation for every checkpoint tensor.
        let buffer = std::cell::RefCell::new(Vec::new());
        let load_as = |name: &str, shape: &[usize], dtype: DType| -> Result<Tensor> {
            crate::check(&st, name, shape)?;
            let mut data = buffer.try_borrow_mut().context("overlapping checkpoint weight loads")?;
            data.clear();
            reader(name)?.read(name, &mut data)?;
            // CUDA can convert BF16 to FP16 after transfer, avoiding a CPU conversion of every weight.
            // Require space for source and destination plus a margin; tight VRAM keeps the old host cast.
            // FP32 also retains its lower peak VRAM use during loading.
            let cast_bytes = (data.len() as u64).saturating_mul(2).saturating_add(64 << 20);
            let cast_on_device = dev.is_cuda()
                && dtype == DType::F16
                && memory.snapshot().is_ok_and(|m| m.available_bytes >= cast_bytes);
            Ok(if cast_on_device || dtype == DType::BF16 {
                // Avoid the intermediate owned CPU tensor. Finish the upload before the next
                // callback overwrites the buffer; do not rely on pageable CUDA copies blocking.
                let tensor = Tensor::from_raw_buffer(&data, DType::BF16, shape, &dev)?;
                dev.synchronize()?;
                tensor.to_dtype(dtype)?
            } else {
                let tensor = Tensor::from_raw_buffer(&data, DType::BF16, shape, &Device::Cpu)?;
                tensor.to_dtype(dtype)?.to_device(&dev)?
            })
        };
        let load = |name: &str, shape: &[usize]| load_as(name, shape, precision.storage());
        // Copy straight from the checked mapping. A second host staging buffer would
        // double peak RAM for the per-layer embedding, several GiB even on Nano.
        let host = |name: &str, shape: &[usize]| -> Result<Tensor> {
            crate::check(&st, name, shape)?;
            let view = st.get(name)?;
            // Keep host weights in their published format. The GPU casts only
            // selected PLE rows and active projections to the compute dtype.
            Ok(Tensor::from_raw_buffer(view.data(), DType::BF16, shape, &Device::Cpu)?)
        };
        let root = if cfg.text_only { "model" } else { "model.language_model" };
        let h = cfg.hidden;
        let mut layers = Vec::with_capacity(range.len());
        for (i, c) in cfg.layers.iter().enumerate().skip(range.start).take(range.len()) {
            let prefix = format!("{root}.layers.{i}");
            let get = |name: &str, shape: &[usize]| {
                let on_host = i < host_layers && name.starts_with(if cfg.moe.is_some() { "experts." } else { "mlp." });
                let key = format!("{prefix}.{name}");
                if on_host {
                    host(&key, shape)
                } else {
                    load(&key, shape)
                }
            };
            let projection = |name: &str, shape: &[usize]| -> Result<packed::Matrix> {
                if let Some(packed) = &packed {
                    let device = if i < host_layers && cfg.moe.is_none() && name.starts_with("mlp.") {
                        &Device::Cpu
                    } else {
                        &dev
                    };
                    let key = format!("{prefix}.{name}");
                    if let Some(matrix) = packed.projection(&key, shape, precision.compute(), device)? {
                        return Ok(matrix);
                    }
                }
                let weight = get(name, shape)?;
                #[cfg(feature = "cuda")]
                if fp8_layers.contains(&i) {
                    let weight = fp8::Weight::new(&weight).with_context(|| format!("quantizing {prefix}.{name}"))?;
                    return Ok(packed::Matrix::Fp8(Box::new(weight)));
                }
                // Gemma4Graph._fp8_block keeps two BF16 layers at each end of mini's 42.
                // Only attention and MLP projections pass here. PLE stays dense.
                #[cfg(feature = "cuda")]
                if w8a16 && (2..40).contains(&i) && shape.iter().all(|d| d.is_multiple_of(128)) {
                    let weight = w8a16::Weight::new(&weight).with_context(|| format!("quantizing {prefix}.{name}"))?;
                    return Ok(packed::Matrix::W8A16(Box::new(weight)));
                }
                Ok(packed::Matrix::dense(weight))
            };
            let qd = c.heads.checked_mul(c.head_dim).context("query dimension overflow")?;
            let kvd = c.kv_heads.checked_mul(c.head_dim).context("KV dimension overflow")?;
            layers.push(Layer {
                moe: cfg
                    .moe
                    .as_ref()
                    .map(|_| moe::Moe::load(cfg, &get, experts.map(|weights| (weights, i, &dev))))
                    .transpose()?,
                input_norm: get("input_layernorm.weight", &[h])?,
                post_attn_norm: get("post_attention_layernorm.weight", &[h])?,
                pre_mlp_norm: get("pre_feedforward_layernorm.weight", &[h])?,
                post_mlp_norm: get("post_feedforward_layernorm.weight", &[h])?,
                scalar: get("layer_scalar", &[1])?,
                q: projection("self_attn.q_proj.weight", &[qd, h])?,
                q_norm: get("self_attn.q_norm.weight", &[c.head_dim])?,
                k: if c.shared_kv { None } else { Some(projection("self_attn.k_proj.weight", &[kvd, h])?) },
                k_norm: if c.shared_kv { None } else { Some(get("self_attn.k_norm.weight", &[c.head_dim])?) },
                v: if c.shared_kv || c.key_equals_value {
                    None
                } else {
                    Some(projection("self_attn.v_proj.weight", &[kvd, h])?)
                },
                o: projection("self_attn.o_proj.weight", &[h, qd])?,
                gate: projection("mlp.gate_proj.weight", &[c.intermediate, h])?,
                up: projection("mlp.up_proj.weight", &[c.intermediate, h])?,
                down: projection("mlp.down_proj.weight", &[h, c.intermediate])?,
                ple_gate: if cfg.per_layer_input == 0 {
                    None
                } else {
                    Some(get("per_layer_input_gate.weight", &[cfg.per_layer_input, h])?)
                },
                ple_projection: if cfg.per_layer_input == 0 {
                    None
                } else {
                    Some(get("per_layer_projection.weight", &[h, cfg.per_layer_input])?)
                },
                ple_norm: if cfg.per_layer_input == 0 {
                    None
                } else {
                    Some(get("post_per_layer_input_norm.weight", &[h])?)
                },
                // The GQA head-to-KV mapping is immutable. Avoid allocating and uploading
                // the same small index tensor for every prompt in every decoder layer.
                head_map: {
                    let indexes = (0..c.heads)
                        .map(|head| u32::try_from(head / (c.heads / c.kv_heads)))
                        .collect::<std::result::Result<Vec<_>, _>>()
                        .context("GQA head index exceeds u32")?;
                    Tensor::from_vec(indexes, c.heads, &dev)?
                },
            });
        }
        #[cfg(feature = "cuda")]
        ensure!(
            !w8a16 || layers.iter().flat_map(Layer::projections).any(|p| matches!(p, packed::Matrix::W8A16(_))),
            "no W8A16-compatible Gemma projections"
        );
        let packed_ple = cfg.layers.len().checked_mul(cfg.per_layer_input).context("PLE dimension overflow")?;
        let encoders = if media {
            // Convert on the host for Metal, including clip bounds and image positions.
            let dtype = if dev.is_metal() { DType::F32 } else { DType::BF16 };
            Some(crate::gemma_encoders::Encoders::load(cfg, &|name, shape| load_as(name, shape, dtype))?)
        } else {
            None
        };
        // Metal expands U1 into dense matrices, so the loaded projection no longer identifies U1.
        let u1_host_mlp_layers = (0..host_layers)
            .filter(|&i| cfg.moe.is_none() && packed.as_ref().is_some_and(|p| p.is_u1_layer(i)))
            .collect();
        let weights = Weights {
            varloop,
            u1_host_mlp_layers,
            w8a16,
            #[cfg(feature = "cuda")]
            lt: match (&dev, precision.compute()) {
                (Device::Cuda(d), DType::F16 | DType::BF16) => Some(Arc::new(crate::cublaslt::Lt::new(d)?)),
                _ => None,
            },
            #[cfg(feature = "cuda")]
            empty_mask_group: Tensor::from_vec(vec![u32::MAX], 1, &dev)?,
            encoders,
            // Tied embedding: input on the first stage, code rows on the last. Middle stages need neither.
            embed: if table_offload {
                Some(offload(&format!("{root}.embed_tokens.weight"), [cfg.vocab, h])?)
            } else if range.start == 0 || range.end == cfg.layers.len() {
                let key = format!("{root}.embed_tokens.weight");
                let shape = &[cfg.vocab, h];
                let compressed = packed
                    .as_ref()
                    .map(|packed| packed.load(&key, shape, precision.compute(), &dev))
                    .transpose()?
                    .flatten();
                Some(match compressed {
                    Some(weight) => weight,
                    None => packed::Embedding::Dense(load(&key, shape)?),
                })
            } else {
                None
            },
            norm: if range.end == cfg.layers.len() { Some(load(&format!("{root}.norm.weight"), &[h])?) } else { None },
            unit_norm: Tensor::ones(
                cfg.layers.iter().map(|layer| layer.head_dim).max().context("Gemma has no layers")?,
                precision.compute(),
                &dev,
            )?,
            layers,
            ple_embed: if packed_ple == 0 {
                None
            } else {
                let key = format!("{root}.embed_tokens_per_layer.weight");
                let shape = [cfg.per_layer_vocab, packed_ple];
                Some(if table_offload {
                    offload(&key, shape)?
                } else {
                    packed::Embedding::Dense(if host_layers > 0 { host(&key, &shape)? } else { load(&key, &shape)? })
                })
            },
            ple_projection: if packed_ple == 0 {
                None
            } else {
                Some(load(&format!("{root}.per_layer_model_projection.weight"), &[packed_ple, h])?)
            },
            ple_norm: if packed_ple == 0 {
                None
            } else {
                Some(load(&format!("{root}.per_layer_projection_norm.weight"), &[cfg.per_layer_input])?)
            },
        };
        drop(buffer);
        #[cfg(feature = "cuda")]
        if !fp8_layers.is_empty() || w8a16 {
            // Publish immutable buffers only after all quantization kernels have completed.
            dev.synchronize()?;
        }
        Ok(Self {
            weights: Arc::new(OnStage::new(&dev, true, &lineage.health, weights)),
            following: Vec::new(),
            range,
            lineage,
            transfers: None,
            dev,
            device,
            cfg: cfg.clone(),
            two_way,
            host_layers,
            chunk_long,
            packed_experts: experts.is_some(),
            precision,
            attention_dtype: DType::F32,
            ops: GemmaOps::Reference,
            metal_readout: None,
            readout,
            gate: None,
            stop: None,
            load_s: start.elapsed().as_secs_f64(),
            processor,
            media_slot: None,
        })
    }

    /// Conservative FP16/BF16 resident checkpoint bytes for one stage; encoder bounds/scalars may occupy less.
    pub fn estimated_stage_bytes(
        dir: &std::path::Path,
        cfg: &GemmaConfig,
        range: Range<usize>,
        media: bool,
    ) -> Result<u64> {
        cfg.validate()?;
        Self::check_split_config(cfg)?;
        ensure!(range.start < range.end && range.end <= cfg.layers.len(), "Gemma stage range outside decoder");
        let mut total = 0u64;
        for path in basal_core::checkpoint::files(dir)? {
            let reader = crate::TensorReader::open(&path)?;
            for (name, (start, end)) in &reader.ranges {
                let selected = if let Some(tail) = name.strip_prefix("model.language_model.layers.") {
                    let (index, _) = tail.split_once('.').context("Gemma layer tensor name")?;
                    range.contains(&index.parse::<usize>().context("Gemma layer tensor index")?)
                } else if name == "model.language_model.embed_tokens.weight" {
                    range.start == 0 || range.end == cfg.layers.len()
                } else if name == "model.language_model.norm.weight" {
                    range.end == cfg.layers.len()
                } else {
                    media && range.start == 0 && !name.starts_with("model.language_model.")
                };
                if selected {
                    total = total
                        .checked_add(end.checked_sub(*start).context("reversed tensor byte range")?)
                        .context("Gemma stage byte count overflow")?;
                }
            }
        }
        // Small generated unit norms/head maps are bounded separately from checkpoint weights.
        let generated = cfg.layers[range]
            .iter()
            .try_fold(0u64, |sum, c| sum.checked_add((c.heads as u64).checked_mul(4)?))
            .context("Gemma generated weight byte count overflow")?;
        total
            .checked_add(generated)
            .and_then(|n| n.checked_add((cfg.layers.iter().map(|l| l.head_dim).max().unwrap_or(0) as u64) * 2 + 4))
            .context("Gemma stage byte count overflow")
    }

    pub fn check_split_config(cfg: &GemmaConfig) -> Result<()> {
        ensure!(!cfg.text_only, "Gemma layer split does not support Cortex recurrent execution");
        ensure!(cfg.per_layer_input == 0, "Gemma layer split does not support per-layer input embeddings");
        ensure!(cfg.layers.iter().all(|c| !c.shared_kv), "Gemma layer split does not support cross-layer KV sharing");
        Ok(())
    }

    pub fn load_split(
        dir: &std::path::Path,
        cfg: &GemmaConfig,
        precision: Precision,
        readout: Readout,
        kernels: crate::Kernels,
        split: &crate::LayerSplit,
        media: bool,
    ) -> Result<Self> {
        cfg.validate()?;
        Self::check_split_config(cfg)?;
        split.check(precision, kernels, cfg!(feature = "cuda"))?;
        let ranges = split.ranges(cfg.layers.len())?;
        let devices = split.devices();
        let identity = crate::gpu_identity(devices[0])?;
        for &device in &devices[1..] {
            ensure!(crate::gpu_identity(device)? == identity, "Gemma layer split needs GPUs of one type");
        }
        let start = Instant::now();
        let lineage = Lineage::default();
        let mut built = Vec::new();
        for (stage, range) in split.stages().iter().zip(ranges) {
            let dev = crate::gpu_device(stage.device)?;
            built.push(Self::load_on(
                dir,
                cfg,
                precision,
                readout,
                dev,
                stage.device,
                Placement::Standard { media: media && range.start == 0, host_layers: 0 },
                None,
                range,
                lineage.clone(),
            )?);
        }
        let mut first = built.remove(0);
        first.following = built;
        first.transfers = Some(Arc::new(crate::TransferStats::for_devices(&devices)));
        first.load_s = start.elapsed().as_secs_f64();
        Ok(first)
    }

    fn stages(&self) -> impl Iterator<Item = &Self> {
        std::iter::once(self).chain(self.following.iter())
    }

    fn table_offload(&self) -> bool {
        matches!(self.weights.get().embed, Some(packed::Embedding::Offloaded(_)))
    }

    fn owners(&self) -> GateOwners {
        GateOwners {
            stop: self.stop.clone(),
            gates: self.stages().map(|s| s.gate.clone()).collect(),
            devs: self.stages().map(|s| s.dev.clone()).collect(),
            health: self.lineage.health.clone(),
            split: !self.following.is_empty(),
        }
    }

    pub fn stage_transfers(&self) -> Option<crate::StageTransfers> {
        self.transfers.clone().map(crate::StageTransfers)
    }

    /// Apply the stage-local policies of `plan` (one per stage, decided with each stage's GPU) before media slots,
    /// gates or forks exist.
    pub fn apply_plan(&mut self, plan: &crate::plan::ResolvedExecutionPlan) -> Result<(), crate::InferenceConfigError> {
        if self.stages().any(|stage| stage.gate.is_some() || stage.media_slot.is_some()) {
            return Err(crate::InferenceConfigError::CacheInitialized);
        }
        crate::inference::check_plan(plan)?;
        let expected = if self.packed_experts {
            crate::KernelSet::GemmaExpertCompactV1
        } else if plan.kernel_set() == crate::KernelSet::GemmaOmniV5 && self.table_offload() && self.two_way.is_some() {
            plan.kernel_set()
        } else {
            crate::KernelSet::V1
        };
        if plan.kernel_set() != expected {
            return Err(crate::InferenceConfigError::PlanMismatch("Gemma kernel set"));
        }
        if plan.precision() != self.precision || plan.readout() != self.readout {
            return Err(crate::InferenceConfigError::PlanMismatch("precision or readout"));
        }
        let crate::plan::ExecutionPolicy::Gemma { stages } = plan.policy() else {
            return Err(crate::InferenceConfigError::PlanMismatch("a Llama policy for a Gemma backend"));
        };
        if stages.len() != 1 + self.following.len() {
            return Err(crate::InferenceConfigError::PlanMismatch("stage count"));
        }
        self.apply_stage_policy(&stages[0]);
        self.metal_readout = plan.metal_path;
        for (stage, policy) in self.following.iter_mut().zip(&stages[1..]) {
            stage.apply_stage_policy(policy);
        }
        Ok(())
    }

    fn apply_stage_policy(&mut self, policy: &crate::plan::GemmaStagePolicy) {
        self.attention_dtype = match policy.attention_products {
            crate::plan::AttentionProducts::F16 => DType::F16,
            crate::plan::AttentionProducts::F32 => DType::F32,
        };
        self.ops = policy.ops;
    }

    fn optimized(&self) -> bool {
        self.ops != GemmaOps::Reference
    }

    fn expert_fused(&self) -> bool {
        self.packed_experts && self.optimized()
    }

    fn block_norm(&self, x: &Tensor, weight: Option<&Tensor>, mini: bool) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if mini
            && matches!(x.dtype(), DType::BF16 | DType::F16)
            && x.is_contiguous()
            && matches!(x.dim(D::Minus1)?, 256 | 512 | 2560)
        {
            let unit = if weight.is_none() {
                Some(self.weights.get().unit_norm.narrow(0, 0, x.dim(D::Minus1)?)?)
            } else {
                None
            };
            if let Some(w) = weight.or(unit.as_ref()).filter(|w| w.dtype() == x.dtype() && w.is_contiguous()) {
                return Ok(x.apply_op2_no_bwd(w, &crate::fused::MiniOp::Norm(self.cfg.rms_eps as f32))?);
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = mini;
        self.decoder_norm(x, weight, self.cfg.rms_eps)
    }

    fn residual(&self, x: &Tensor, y: &Tensor, w: &Tensor, mini: bool) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if mini
            && self.cfg.hidden == 2560
            && [x, y, w]
                .iter()
                .all(|t| t.dtype() == DType::F16 && t.is_contiguous() && t.layout().start_offset().is_multiple_of(4))
        {
            let op = crate::fused::MiniNormAdd::Residual { eps: self.cfg.rms_eps as f32 };
            return Ok(y.apply_op3_no_bwd(x, w, &op)?);
        }
        Ok((x + self.block_norm(y, Some(w), mini)?)?)
    }

    fn decoder_norm(&self, x: &Tensor, weight: Option<&Tensor>, eps: f64) -> Result<Tensor> {
        if self.optimized() && matches!(x.dtype(), DType::F16 | DType::BF16) {
            let unit = if weight.is_none() {
                Some(self.weights.get().unit_norm.narrow(0, 0, x.dim(D::Minus1)?)?)
            } else {
                None
            };
            if let Some(w) = weight.or(unit.as_ref()).filter(|w| w.dtype() == x.dtype()) {
                #[cfg(feature = "cuda")]
                if self.ops.is_omni() && x.dtype() == DType::BF16 && matches!(w.elem_count(), 256 | 512 | 1536 | 2560) {
                    return Ok(crate::gemma_ops::omni_norm(x, w, eps as f32)?);
                }
                #[cfg(feature = "cuda")]
                if self.packed_experts && matches!(w.elem_count(), 256 | 512 | 2816) {
                    return Ok(crate::gemma_ops::expert_norm(x, w, eps as f32)?);
                }
                // Candle's CUDA half-precision kernels convert both operands to FP32,
                // with the same reduction and affine multiplication as its FP32 kernel.
                // Only the final store rounds to the output dtype; avoid the three explicit casts.
                // For non-affine V normalization this replaces mean/pow with RMSNorm's
                // reduction/rsqrt, a numerical change evaluated against upstream FP32.
                return Ok(candle_nn::ops::rms_norm(&x.contiguous()?, w, eps as f32)?);
            }
        }
        norm(x, weight, eps)
    }

    fn layer_scale(&self, x: &Tensor, scale: &Tensor) -> Result<Tensor> {
        let scale = scale.to_dtype(x.dtype())?;
        #[cfg(feature = "cuda")]
        if self.optimized() {
            return Ok(crate::gemma_ops::scale(x, &scale)?);
        }
        Ok(x.broadcast_mul(&scale)?)
    }

    fn project(
        &self,
        x: &Tensor,
        weight: &packed::Matrix,
        update: &LayerUpdate<'_>,
        projection: Projection,
        shared: Option<&mut packed::SharedInput>,
    ) -> Result<Tensor> {
        let base = if let Some(output) = weight.quantized_gemm(x, shared)? {
            output
        } else {
            let w = weight.materialize()?;
            if w.device().is_cpu() {
                self.linear(x, &w.to_device(&self.dev)?)?
            } else {
                self.linear(x, &w)?
            }
        };
        update.apply(projection, x, base)
    }

    fn gelu(&self, x: &Tensor) -> Result<Tensor> {
        // Cortex and Omni 2 evaluate GELU-tanh in FP32, then round before multiplying the up projection.
        if self.cfg.text_only || self.two_way.is_some() {
            return Ok(x.to_dtype(DType::F32)?.gelu()?.to_dtype(x.dtype())?);
        }
        Ok(x.gelu()?)
    }

    fn mlp(&self, input: &Tensor, layer: &Layer, update: &LayerUpdate<'_>, mini: bool) -> Result<Tensor> {
        let (gate, up) = {
            let mut shared = packed::SharedInput::default();
            let gate = self.project(input, &layer.gate, update, Projection::Gate, Some(&mut shared))?;
            let up = self.project(input, &layer.up, update, Projection::Up, Some(&mut shared))?;
            (gate, up)
        };
        let hidden = self.gelu_mul(&gate, &up, mini)?;
        drop((gate, up));
        self.project(&hidden, &layer.down, update, Projection::Down, None)
    }

    const LONG_PROMPT: usize = 4096;
    // Two-way collapse limit for Omni, independent of Compact chunk sizes.
    const OMNI_LONG_LIMIT: usize = 4096;
    const OMNI_INITIAL_KV: usize = 32_768;
    const OMNI_DOCUMENT_LIMIT: usize = 131_072;

    // Compact runs one unpadded prompt. The raw Q projection and the post-attention
    // residual each own their storage, and each block reads only the rows it replaces.
    fn compact_blocks(
        &self,
        x: Tensor,
        rows: usize,
        apply: impl Fn(&Tensor, usize) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let n = x.dim(1)?;
        if !self.chunk_long || n <= Self::LONG_PROMPT {
            return apply(&x, 0);
        }
        for start in (0..n).step_by(rows) {
            let part = x.narrow(1, start, rows.min(n - start))?;
            x.slice_set(&apply(&part, start)?, 1, start)?;
        }
        Ok(x)
    }

    fn finish_layer(
        &self,
        x: Tensor,
        i: usize,
        update: &LayerUpdate<'_>,
        feedback: Option<&varloop::Feedback<'_>>,
        ple: Option<&Tensor>,
        mini: bool,
    ) -> Result<Tensor> {
        let l = &self.weights.get().layers[i];
        let run = |residual: &Tensor| -> Result<Tensor> {
            let mixed = feedback.map(|f| f.feedforward(residual)).transpose()?;
            let ff = mixed.as_ref().unwrap_or(residual);
            let input = self.block_norm(ff, Some(&l.pre_mlp_norm), mini)?;
            // The MLP acts independently on each token. A partial 64-row
            // tile already computes the missing rows in all three GEMMs.
            // The M1 Pro sweep covered up to 256 rows. Otherwise keep the 1/16 padding limit.
            let rows = input.dim(1)?;
            let pad = rows.next_multiple_of(32) - rows;
            let mut mlp = if mini
                && feedback.is_none()
                && input.dtype() == DType::F16
                && (32..=512).contains(&rows)
                && pad != 0
                && ((rows <= 256 && rows % 64 > 32) || pad <= rows / 16)
            {
                let padded = input.pad_with_zeros(1, 0, pad)?;
                self.mlp(&padded, l, update, mini)?.narrow(1, 0, rows)?
            } else {
                self.mlp(&input, l, update, mini)?
            };
            drop(input);
            if let Some(moe) = &l.moe {
                mlp = moe.forward(ff, &mlp, self.cfg.rms_eps, |x, w| {
                    if self.expert_fused() {
                        self.decoder_norm(x, Some(w), self.cfg.rms_eps)
                    } else {
                        norm(x, Some(w), self.cfg.rms_eps)
                    }
                })?;
            }
            drop(mixed);
            let mut x = self.residual(residual, &mlp, &l.post_mlp_norm, mini)?;
            drop(mlp);
            if let (Some(ple), Some(gate), Some(proj), Some(w)) = (ple, &l.ple_gate, &l.ple_projection, &l.ple_norm) {
                let gate = self.linear(&x, gate)?;
                let up = ple.narrow(2, i, 1)?.squeeze(2)?;
                let signal = if mini && gate.dtype() == DType::F16 {
                    self.gelu_mul(&gate, &up.contiguous()?, true)?
                } else if self.two_way.is_some() {
                    self.gelu_mul(&gate, &up, false)?
                } else {
                    (self.gelu(&gate)? * up)?
                };
                x = self.residual(&x, &self.linear(&signal, proj)?, w, mini)?;
            }
            self.layer_scale(&x, &l.scalar)
        };
        if feedback.is_some() || l.moe.is_some() {
            return run(&x);
        }
        self.compact_blocks(x, 2048, |part, _| run(part))
    }

    fn gelu_mul(&self, gate: &Tensor, up: &Tensor, mini: bool) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if mini
            && matches!(gate.dtype(), DType::BF16 | DType::F16)
            && up.dtype() == gate.dtype()
            && gate.is_contiguous()
            && up.is_contiguous()
        {
            return Ok(gate.apply_op2_no_bwd(up, &crate::fused::MiniOp::GeluMul)?);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = mini;
        #[cfg(feature = "cuda")]
        if self.optimized() {
            return Ok(crate::gemma_ops::gelu_mul(gate, up, self.two_way.is_some())?);
        }
        Ok((self.gelu(gate)? * up)?)
    }

    /// An invariant table takes precedence. The adaptive two-way CUDA profile also
    /// shares uncovered projections across rows and may round differently by batch.
    fn linear(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        let (batch, _, _) = x.dims3()?;
        #[cfg(feature = "cuda")]
        if let Some(lt) = &self.weights.get().lt {
            let (_, n, k) = x.dims3()?;
            let out = w.dim(0)?;
            if lt.is_invariant() && lt.covers(out, k, x.dtype()) {
                let w = w.to_dtype(x.dtype())?;
                return Ok(crate::cublaslt::matmul_nt(lt, &x.contiguous()?.reshape((batch * n, k))?, &w)?
                    .reshape((batch, n, out))?);
            }
        }
        #[cfg(target_os = "macos")]
        if self.metal_readout == Some(MetalPath::MiniReadout)
            && batch == 1
            && x.dtype() == DType::F16
            && w.dtype() == DType::F16
            && x.is_contiguous()
            && w.is_contiguous()
        {
            let (_, rows, k) = x.dims3()?;
            let n = w.dim(0)?;
            // Keep Candle's GEMV for the single readout. A 32-row tile
            // avoids half-empty 64-row groups on a short final tile.
            if (32..=Self::OMNI_LONG_LIMIT).contains(&rows) && k >= 512 && n >= 512 {
                return Ok(crate::gemm::mini_projection(&x.reshape((rows, k))?, w)?.reshape((1, rows, n))?);
            }
        }
        if self.optimized() && self.two_way.is_some() {
            return linear(x, w);
        }
        let rows: Vec<Tensor> =
            (0..batch).map(|i| Ok(linear(&x.narrow(0, i, 1)?.squeeze(0)?, w)?.unsqueeze(0)?)).collect::<Result<_>>()?;
        Ok(Tensor::cat(&rows, 0)?)
    }

    pub fn gemm_table_missing(&self) -> Vec<(usize, usize)> {
        self.stages()
            .flat_map(Self::local_gemm_table_missing)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    fn local_gemm_table_missing(&self) -> Vec<(usize, usize)> {
        #[cfg(feature = "cuda")]
        if let Some(lt) = &self.weights.get().lt {
            if lt.is_invariant() {
                // The configuration was validated at load time; enumerate the actual resident projections.
                let mut shapes = std::collections::BTreeSet::new();
                for layer in &self.weights.get().layers {
                    for weight in layer.projections() {
                        if let Some(shape) = weight.gemm_table_shape() {
                            shapes.insert(shape);
                        }
                    }
                    for weight in [&layer.ple_gate, &layer.ple_projection].into_iter().flatten() {
                        if let Ok((n, k)) = weight.dims2() {
                            shapes.insert((n, k));
                        }
                    }
                }
                if let Some(weight) = &self.weights.get().ple_projection {
                    if let Ok(shape) = weight.dims2() {
                        shapes.insert(shape);
                    }
                }
                return shapes.into_iter().filter(|(n, k)| !lt.covers(*n, *k, self.precision.compute())).collect();
            }
        }
        Vec::new()
    }

    /// Accept only an invariant table for this GPU/library/dtype; uncovered shapes use fixed GEMMs.
    /// `v`: the validated table of the plan, `name` names it in messages.
    pub fn load_gemm_table(&mut self, v: &Value, name: &str) -> Result<usize> {
        let mut total = 0;
        for stage in std::iter::once(&*self).chain(self.following.iter()) {
            stage.bind()?;
            total += stage.load_local_gemm_table(v, name)?;
        }
        Ok(total)
    }

    fn bind(&self) -> Result<()> {
        ensure!(!self.lineage.health.is_lost(), crate::LOST);
        match crate::bind_twice(&self.dev) {
            crate::Twice::First => Ok(()),
            crate::Twice::Second(e) => anyhow::bail!("binding Gemma stage {}: first attempt failed ({e})", self.device),
            crate::Twice::Neither(a, b) => {
                self.lineage.health.mark_lost();
                anyhow::bail!("binding Gemma stage {} failed twice ({a}; {b})", self.device)
            }
        }
    }

    fn load_local_gemm_table(&self, value: &Value, name: &str) -> Result<usize> {
        #[cfg(feature = "cuda")]
        if let Some(lt) = &self.weights.get().lt {
            crate::check_gemm_table(value, self.device)?;
            let entries = crate::table_entries(value)?;
            ensure!(
                !entries.is_empty() && entries.iter().all(|e| e.dtype == self.precision.compute()),
                "Gemma GEMM table dtype must match the selected compute dtype"
            );
            lt.load_invariant(&entries)?;
            lt.validate_invariant()?;
            return Ok(entries.len());
        }
        #[cfg(not(feature = "cuda"))]
        let _ = value;
        anyhow::bail!("Gemma GEMM tables require CUDA half precision ({name})")
    }

    // Rotations within a step share offset and dtype. Sparse tables are scoped to one workset pass in layers().
    fn rotary<'a>(
        &self,
        n: usize,
        cfg: &GemmaLayerConfig,
        offset: usize,
        positions: Option<&[u32]>,
        cache: &'a mut Vec<Rotary>,
        mini: bool,
    ) -> Result<&'a Rotary> {
        let d = cfg.head_dim;
        let half = d / 2;
        let index = match cache.iter().position(|r| {
            r.cos.dims()[1] == n
                && r.head_dim == d
                && r.theta.to_bits() == cfg.rope_theta.to_bits()
                && r.fraction.to_bits() == cfg.rotary_fraction.to_bits()
        }) {
            Some(index) => index,
            None => {
                let rotary = (cfg.rotary_fraction * d as f64 / 2.0) as usize;
                let theta = cfg.rope_theta as f32;
                let inv: Vec<f32> = (0..half)
                    .map(|j| if j < rotary { 1.0 / theta.powf((2 * j) as f32 / d as f32) } else { 0.0 })
                    .collect();
                // Metal rope_thd reads one angle per pair. Broadcast RoPE
                // on the other paths needs both copies in the head dimension.
                let copies = if mini { 1 } else { 2 };
                let width = copies * half;
                let mut cos = Vec::with_capacity(n * width);
                let mut sin = Vec::with_capacity(n * width);
                for i in 0..n {
                    let pos = positions.map_or(offset + i, |p| p[i] as usize);
                    let angles: Vec<f32> = inv.iter().map(|f| *f * pos as f32).collect();
                    for _ in 0..copies {
                        cos.extend(angles.iter().map(|a| a.cos()));
                        sin.extend(angles.iter().map(|a| a.sin()));
                    }
                }
                let index = cache.len();
                cache.push(Rotary {
                    head_dim: d,
                    theta: cfg.rope_theta,
                    fraction: cfg.rotary_fraction,
                    cos: Tensor::from_vec(cos, (1, n, 1, width), &self.dev)?.to_dtype(self.precision.compute())?,
                    sin: Tensor::from_vec(sin, (1, n, 1, width), &self.dev)?.to_dtype(self.precision.compute())?,
                });
                index
            }
        };
        Ok(&cache[index])
    }

    fn rotate(&self, raw: &Tensor, weight: Option<&Tensor>, r: &Rotary, start: usize, mini: bool) -> Result<Tensor> {
        let x = self.block_norm(raw, weight, mini)?;
        let n = x.dim(1)?;
        let cos = r.cos.narrow(1, start, n)?;
        let sin = r.sin.narrow(1, start, n)?;
        if mini {
            return Ok(candle_nn::rotary_emb::rope_thd(
                &x,
                &cos.reshape((n, r.head_dim / 2))?,
                &sin.reshape((n, r.head_dim / 2))?,
            )?);
        }
        #[cfg(feature = "cuda")]
        if self.optimized() && matches!(x.dtype(), DType::F16 | DType::BF16) {
            return Ok(crate::gemma_ops::rope(&x, &cos, &sin)?);
        }
        let half = r.head_dim / 2;
        let rotated = Tensor::cat(&[&x.narrow(3, half, half)?.neg()?, &x.narrow(3, 0, half)?], 3)?;
        Ok((x.broadcast_mul(&cos)? + rotated.broadcast_mul(&sin)?)?)
    }

    fn attention_mask(
        &self,
        kv: &Kv,
        c: &GemmaLayerConfig,
        offset: usize,
        input: &AttentionMask<'_>,
        start: usize,
        len: usize,
    ) -> Result<Tensor> {
        let k_len = kv.k.dim(1)?;
        let mut mask = vec![f32::NEG_INFINITY; len.checked_mul(k_len).context("attention mask overflow")?];
        for i in 0..len {
            let pos = input.positions.map_or(offset + start + i, |p| p[start + i] as usize);
            for j in 0..k_len {
                let key_pos = kv.start + j;
                let vision = input
                    .groups
                    .get(pos)
                    .copied()
                    .flatten()
                    .is_some_and(|g| input.groups.get(key_pos) == Some(&Some(g)));
                let in_window = !c.sliding || pos < self.cfg.sliding_window || key_pos > pos - self.cfg.sliding_window;
                if (key_pos <= pos && in_window) || (vision && (self.cfg.unified || (c.sliding && in_window))) {
                    mask[i * k_len + j] = 0.0;
                }
            }
        }
        Ok(Tensor::from_vec(mask, (len, k_len), &self.dev)?)
    }

    fn attention_probs(
        &self,
        scores: &Tensor,
        kv: &Kv,
        c: &GemmaLayerConfig,
        offset: usize,
        mask: &AttentionMask<'_>,
        start: usize,
    ) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        let short = self.ops.is_omni()
            && mask.two_way
            && !mask.has_image_groups
            && mask.positions.is_none()
            && offset == 0
            && start == 0
            && kv.start == 0
            && (mask.last_only || scores.dim(1)? == scores.dim(2)?)
            && scores.dim(2)? <= self.cfg.sliding_window.min(256);
        // Full sliding queries use the positional mask below. After collapse the
        // per-row mask already accounts for both the window and right padding.
        if mask.two_way && (!c.sliding || mask.last_only) {
            let masked;
            let scores = if let Some(padding) = mask.padding {
                let (_, queries, keys) = scores.dims3()?;
                let rows = scores.reshape(((), c.heads, queries, keys))?.broadcast_add(padding)?;
                masked = rows.reshape(scores.shape())?;
                &masked
            } else {
                scores
            };
            #[cfg(feature = "cuda")]
            if short {
                return Ok(crate::gemma_ops::omni_softmax(scores, false)?);
            }
            return Ok(candle_nn::ops::softmax_last_dim(scores)?);
        }
        #[cfg(feature = "cuda")]
        if short {
            return Ok(crate::gemma_ops::omni_softmax(scores, true)?);
        }
        #[cfg(feature = "cuda")]
        if mask.positions.is_none() && !(self.cfg.unified && self.two_way.is_some() && mask.has_image_groups) {
            return Ok(crate::fused::gemma_masked_softmax(
                scores,
                mask.device_groups,
                crate::fused::GemmaMask {
                    query_start: offset + start,
                    key_start: kv.start,
                    window: if c.sliding { self.cfg.sliding_window } else { 0 },
                    use_groups: c.sliding && mask.has_image_groups,
                },
            )?);
        }
        // The positional kernel assumes contiguous queries and a sliding window even within images.
        let dense = self.attention_mask(kv, c, offset, mask, start, scores.dim(1)?)?;
        Ok(candle_nn::ops::softmax_last_dim(&scores.broadcast_add(&dense)?)?)
    }

    // Both WorkSet salience and the final Compact readout use one query per head. The
    // queries sharing a key form the rows of one matrix [group, dim] for that KV head.
    fn grouped_scores(q: &Tensor, k: &Tensor, dtype: DType) -> Result<Tensor> {
        let (_, _, heads, d) = q.dims4()?;
        let kv_heads = k.dim(2)?;
        let query = q.reshape((kv_heads, heads / kv_heads, d))?.to_dtype(dtype)?;
        let key = k.squeeze(0)?.transpose(0, 1)?.to_dtype(dtype)?.contiguous()?;
        Ok(query.matmul(&key.transpose(1, 2)?)?)
    }

    // One K/V head serves every query head. Keep Q and the output in token-major
    // order and multiply by the original K/V matrices, without expanding either.
    fn nano_attention(q: &Tensor, kv: &Kv, sliding: bool, causal: &Tensor) -> Result<Tensor> {
        let (_, n, heads, dim) = q.dims4()?;
        let query = q.reshape((n * heads, dim))?.to_dtype(DType::F32)?;
        let key = kv.k.reshape((n, dim))?.to_dtype(DType::F32)?;
        let scores = query.matmul(&key.t()?)?;
        let scores = if sliding {
            scores.reshape((n, heads, n))?.broadcast_add(causal)?.reshape((n * heads, n))?
        } else {
            scores
        };
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let value = kv.v.reshape((n, dim))?.to_dtype(DType::F32)?;
        Ok(probs.matmul(&value)?.to_dtype(q.dtype())?.reshape((1, n, heads * dim))?)
    }

    // Each KV head serves four consecutive query heads. A tile ends
    // at its last visible key, so the kernel can infer each row's position.
    // Unmasked global layers attend to the whole two-way prompt.
    fn mini_attention(q: &Tensor, kv: &Kv, offset: usize, window: Option<usize>) -> Result<Tensor> {
        let (_, n, _, dim) = q.dims4()?;
        let past = window.map_or(0, |w| offset.min(w - 1));
        ensure!(kv.k.dim(1)? == past + n && kv.k.dims() == kv.v.dims(), "Mini attention cache length");
        // FP16 inputs use the half GEMM with float accumulators. The
        // softmax reduction stays in float; only its output rounds to half.
        let dt = if q.dtype() == DType::F16 { DType::F16 } else { DType::F32 };
        let key = mini_heads(&kv.k.squeeze(0)?, dt)?;
        let value = mini_heads(&kv.v.squeeze(0)?, dt)?;
        let mut tiles = Vec::new();
        // Smaller sliding tiles avoid multiplying up to 511 masked keys
        // per row. Bound each global score tile by 128 MiB at eight heads
        // even in FP32, shrinking from 512 to 32 queries as the cache grows.
        let tile = if window == Some(512) { 128 } else { QUERY_TILE.min((128 << 20) / ((past + n) * 8 * 4)).max(1) };
        for start in (0..n).step_by(tile) {
            let len = tile.min(n - start);
            let groups = q.narrow(1, start, len)?.reshape((len, 2, 4 * dim))?;
            let query = mini_heads(&groups, dt)?.reshape((2, len * 4, dim))?;
            let (first, end) = window.map_or((0, n), |w| ((past + start + 1).saturating_sub(w), past + start + len));
            // Metal GEMM takes the stride between KV heads from the view.
            let k = key.narrow(1, first, end - first)?;
            let scores = query.matmul(&k.transpose(1, 2)?)?;
            let probs = if window.is_none() && dt == DType::F32 {
                candle_nn::ops::softmax_last_dim(&scores)?
            } else {
                scores.apply_op1_no_bwd(&crate::fused::MiniSoftmax(window))?
            };
            let v = value.narrow(1, first, end - first)?;
            let out = probs.matmul(&v)?;
            let merged = mini_heads(&out.reshape((2, len, 4 * dim))?, q.dtype())?;
            tiles.push(merged.reshape((1, len, 8 * dim))?);
        }
        Ok(Tensor::cat(&tiles, 1)?)
    }

    fn grouped_readout(
        &self,
        q: &Tensor,
        kv: &Kv,
        c: &GemmaLayerConfig,
        position: usize,
        mask: &AttentionMask<'_>,
    ) -> Result<Tensor> {
        let dtype = self.attention_dtype;
        let scores = Self::grouped_scores(q, &kv.k, dtype)?.to_dtype(DType::F32)?;
        // The positional mask must see a single token at its original position for every head.
        let rows = scores.reshape((c.heads, 1, kv.k.dim(1)?))?;
        let probs = self.attention_probs(&rows, kv, c, position, mask, 0)?.reshape(scores.shape())?;
        let value = kv.v.squeeze(0)?.transpose(0, 1)?.to_dtype(dtype)?.contiguous()?;
        Ok(probs.to_dtype(dtype)?.matmul(&value)?.to_dtype(q.dtype())?.reshape((1, 1, c.heads * c.head_dim))?)
    }

    // Long prompts keep unique GQA K/V and bound the score workspace, including explicit FP32.
    fn attention_long(
        &self,
        q: &Tensor,
        kv: &Kv,
        c: &GemmaLayerConfig,
        offset: usize,
        mask: &AttentionMask<'_>,
        dtype: DType,
    ) -> Result<Tensor> {
        let (_, n, _, _) = q.dims4()?;
        let k_len = kv.k.dim(1)?;
        let group = c.heads / c.kv_heads;
        let query = q.squeeze(0)?.transpose(0, 1)?;
        let tile = QUERY_TILE.min((128 << 20) / (k_len * group * 4)).max(1);
        let output = Tensor::zeros((n, c.heads, c.head_dim), q.dtype(), q.device())?;
        for head in 0..c.kv_heads {
            let key = kv.k.squeeze(0)?.narrow(1, head, 1)?.squeeze(1)?.to_dtype(dtype)?.t()?.contiguous()?;
            let key = key.unsqueeze(0)?.broadcast_as((group, c.head_dim, k_len))?;
            let value = kv.v.squeeze(0)?.narrow(1, head, 1)?.squeeze(1)?.to_dtype(dtype)?.contiguous()?;
            let value = value.unsqueeze(0)?.broadcast_as((group, k_len, c.head_dim))?;
            let query = query.narrow(0, head * group, group)?;
            for start in (0..n).step_by(tile) {
                let len = tile.min(n - start);
                let part = query.narrow(1, start, len)?.to_dtype(dtype)?.contiguous()?;
                let scores = part.matmul(&key)?.to_dtype(DType::F32)?;
                let probs = self.attention_probs(&scores, kv, c, offset, mask, start)?;
                let out = probs.to_dtype(dtype)?.matmul(&value)?.to_dtype(q.dtype())?;
                output.narrow(0, start, len)?.slice_set(&out.transpose(0, 1)?.contiguous()?, 1, head * group)?;
            }
        }
        Ok(output.reshape((1, n, c.heads * c.head_dim))?)
    }

    fn attention_inputs(
        &self,
        q: &Tensor,
        kv: &Kv,
        c: &GemmaLayerConfig,
        map: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        #[cfg(feature = "cuda")]
        if self.optimized() {
            let keys = if self.ops.is_omni() { Pack::OmniKeys } else { Pack::Keys };
            return Ok((
                attention_pack(&kv.k, c.heads, keys)?,
                attention_pack(&kv.v, c.heads, Pack::Rows)?,
                attention_pack(q, c.heads, Pack::Rows)?,
            ));
        }
        let (batch, n, _, _) = q.dims4()?;
        let k_len = kv.k.dim(1)?;
        let attention_dtype = self.attention_dtype;
        // FP32 attention batches heads into one matrix product. GQA heads select their shared K/V.
        let key =
            kv.k.index_select(map, 2)?
                .permute((0, 2, 1, 3))?
                .contiguous()?
                .reshape((batch * c.heads, k_len, c.head_dim))?
                .to_dtype(attention_dtype)?;
        let key = key.transpose(1, 2)?.contiguous()?;
        let value =
            kv.v.index_select(map, 2)?
                .permute((0, 2, 1, 3))?
                .contiguous()?
                .reshape((batch * c.heads, k_len, c.head_dim))?
                .to_dtype(attention_dtype)?;
        let query = q
            .permute((0, 2, 1, 3))?
            .contiguous()?
            .reshape((batch * c.heads, n, c.head_dim))?
            .to_dtype(attention_dtype)?;
        Ok((key, value, query))
    }

    // Two-way text or one causal chunk including its cached prefix. Pack the GQA group into query rows so each
    // prompt/KV head needs just one K and V matrix for both batched products.
    #[cfg(feature = "cuda")]
    fn omni_long_attention(
        &self,
        q: &Tensor,
        kv: &Kv,
        c: &GemmaLayerConfig,
        mask: &AttentionMask<'_>,
    ) -> Result<Tensor> {
        let (batch, n, heads, dim) = q.dims4()?;
        let matrices = batch * c.kv_heads;
        let group = heads / c.kv_heads;
        let k_len = kv.k.dim(1)?;
        // For a causal chunk the last query is at the end of the cached sequence.
        let past = k_len - n;
        // Causal KV stays in [1, tokens, kv_heads, dim]. Strided batched GEMM
        // reads it directly, avoiding a full transpose and a second FP32 copy of V.
        let direct = !mask.two_way;
        let causal = c.sliding || direct;
        let (key, value) = if direct {
            (kv.k.clone(), kv.v.clone())
        } else {
            (kv.k.transpose(1, 2)?.reshape((matrices, k_len, dim))?, attention_pack(&kv.v, c.kv_heads, Pack::Rows)?)
        };
        // Each document tile uses at most the plan's FP32 score budget. A multiple
        // of 32 keeps full query tiles aligned as the cached prefix grows.
        let tile = if c.sliding {
            256
        } else {
            let rows = (self.ops.score_mib() << 20) / (batch * heads * k_len * 4);
            QUERY_TILE.min(rows / 32 * 32).max(1)
        };
        let mut tiles = Vec::with_capacity(n.div_ceil(tile));
        for start in (0..n).step_by(tile) {
            let len = tile.min(n - start);
            // Keep at most one extra key on the left to align the window.
            // The per-row causal mask also hides right padding from live queries.
            let query_start = past + start;
            let first = if c.sliding { query_start.saturating_sub(self.cfg.sliding_window) } else { 0 };
            let end = if causal { query_start + len } else { n };
            let keys = end - first;
            let query = q.narrow(1, start, len)?.transpose(1, 2)?.reshape((matrices, group * len, dim))?;
            let scores =
                crate::gemma_ops::omni_scores(&query, &key, first..end)?.reshape((batch * heads, len, keys))?;
            drop(query);
            let probs = if causal {
                crate::fused::positional_masked_softmax(
                    &scores,
                    mask.device_groups,
                    crate::fused::GemmaMask {
                        // Both coordinates are relative to kv.start.
                        query_start,
                        key_start: first,
                        window: if c.sliding { self.cfg.sliding_window } else { 0 },
                        use_groups: false,
                    },
                    if direct { DType::BF16 } else { DType::F32 },
                )?
            } else {
                self.attention_probs(&scores, kv, c, 0, mask, start)?
            };
            drop(scores);
            let probs = probs.reshape((matrices, group * len, keys))?;
            // With batch one the interleaved window stays contiguous even at a nonzero offset.
            let values = value.narrow(1, first, keys)?;
            let out = if direct { crate::gemma_ops::omni_values(&probs, &values)? } else { probs.matmul(&values)? };
            tiles.push(out.reshape((batch, heads, len, dim))?.transpose(1, 2)?.to_dtype(q.dtype())?);
        }
        Ok(Tensor::cat(&tiles, 1)?.reshape((batch, n, heads * dim))?)
    }

    fn attention(
        &self,
        q: &Tensor,
        kv: &Kv,
        c: &GemmaLayerConfig,
        offset: usize,
        mask: &AttentionMask<'_>,
        map: &Tensor,
    ) -> Result<Tensor> {
        let attention_dtype = self.attention_dtype;
        let (batch, n, _, _) = q.dims4()?;
        if batch > 1 && !self.optimized() && !mask.two_way {
            let mut parts = Vec::with_capacity(batch);
            for i in 0..batch {
                let kv = Kv { k: kv.k.narrow(0, i, 1)?, v: kv.v.narrow(0, i, 1)?, start: kv.start };
                parts.push(self.attention(&q.narrow(0, i, 1)?, &kv, c, offset, mask, map)?);
            }
            return Ok(Tensor::cat(&parts, 0)?);
        }
        // Text buckets share positions and a causal/sliding mask; flattening batch and heads
        // keeps each matrix independent. Media prompts are restricted to batch=1 in step.
        // The tile bound below includes the full batch, so score workspace stays bounded.
        let k_len = kv.k.dim(1)?;
        #[cfg(feature = "cuda")]
        let omni_tile = if mask.two_way {
            !mask.last_only
                && offset == 0
                && kv.start == 0
                && n == k_len
                && (257..=Self::OMNI_LONG_LIMIT).contains(&n)
                && batch <= Self::OMNI_LONG_LIMIT / n
        } else {
            // A final global singleton also reads the interleaved prefix directly.
            batch == 1
                && ((!mask.last_only && (2..=self.ops.prefill_chunk()).contains(&n)) || (n == 1 && !c.sliding))
                && k_len <= Self::OMNI_DOCUMENT_LIMIT
                && kv.start <= offset
                && n <= k_len
                && offset - kv.start == k_len - n
        };
        #[cfg(feature = "cuda")]
        if self.ops.is_omni()
            && omni_tile
            && !mask.has_image_groups
            && mask.positions.is_none()
            && attention_dtype == DType::F32
            && q.dtype() == DType::BF16
            && kv.k.dtype() == DType::BF16
            && kv.v.dtype() == DType::BF16
            && c.heads == 8
            && matches!((self.cfg.hidden, c.kv_heads), (1536, 1) | (2560, 2))
            && matches!((c.sliding, c.head_dim), (true, 256) | (false, 512))
            && self.cfg.sliding_window == 512
        {
            return self.omni_long_attention(q, kv, c, mask);
        }
        #[cfg(feature = "cuda")]
        if self.expert_fused()
            && batch == 1
            && n > 1
            && n == k_len
            && offset == 0
            && kv.start == 0
            && mask.positions.is_none()
            && mask.padding.is_none()
            && matches!((c.sliding, c.head_dim), (true, 256) | (false, 512))
        {
            let window = if c.sliding { self.cfg.sliding_window } else { 0 };
            return Ok(crate::gemma_ops::expert_attention(q, &kv.k, &kv.v, window, mask.two_way)?);
        }
        let group_readout = (self.metal_readout.is_some() && mask.last_only)
            || self.packed_experts
            || (self.chunk_long && k_len > Self::LONG_PROMPT)
            || (self.ops.is_omni() && !mask.two_way);
        if group_readout && batch == 1 && n == 1 && c.heads > c.kv_heads {
            return self.grouped_readout(q, kv, c, offset, mask);
        }
        if batch == 1 && k_len > Self::LONG_PROMPT {
            return self.attention_long(q, kv, c, offset, mask, attention_dtype);
        }
        let query_tile = QUERY_TILE.min((128 << 20) / (k_len * c.heads * batch * 4)).max(1);
        let (key, value, query) = self.attention_inputs(q, kv, c, map)?;
        let mut tiles = Vec::new();
        // Bound score tiles; CUDA derives the positional mask inside the softmax kernel.
        for start in (0..n).step_by(query_tile) {
            let len = (n - start).min(query_tile);
            let scores = query.narrow(1, start, len)?.contiguous()?.matmul(&key)?.to_dtype(DType::F32)?;
            let probabilities = self.attention_probs(&scores, kv, c, offset, mask, start)?;
            let out = probabilities.to_dtype(attention_dtype)?.matmul(&value)?;
            // A single full Omni tile can round FP32 to BF16 while merging heads.
            #[cfg(feature = "cuda")]
            if self.ops.is_omni()
                && mask.two_way
                && len == n
                && n == k_len
                && short_omni_shape(batch, n, c.heads, c.head_dim)
                && out.dtype() == DType::F32
                && q.dtype() == DType::BF16
            {
                let dims = crate::fused::HeadDims { b: batch, l: n, nh: c.heads, nkv: c.kv_heads, hd: c.head_dim };
                let heads = out.reshape((batch, c.heads, n, c.head_dim))?;
                let merged = crate::fused::merge_heads(&heads, dims, DType::BF16)?;
                return Ok(merged.reshape((batch, n, c.heads * c.head_dim))?);
            }
            tiles.push(out.to_dtype(q.dtype())?);
        }
        Ok(Tensor::cat(&tiles, 1)?
            .reshape((batch, c.heads, n, c.head_dim))?
            .permute((0, 2, 1, 3))?
            .contiguous()?
            .reshape((batch, n, c.heads * c.head_dim))?)
    }

    fn layer_inputs(&self, context: Tensor, identity: Tensor, w: &Tensor, factor: f64, mini: bool) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if mini && self.cfg.per_layer_input == 256 && w.dtype() == DType::F16 {
            let op = crate::fused::MiniNormAdd::Ple { factor: factor as f32, eps: self.cfg.rms_eps as f32 };
            return Ok(context.apply_op3_no_bwd(&identity, w, &op)?);
        }
        // Omni 2 uses Python scalars, with only the result rounded to the model dtype.
        let dt = context.dtype();
        let scaled = |x: Tensor, factor: f64| -> Result<Tensor> {
            if self.two_way.is_some() {
                return Ok((x.to_dtype(DType::F32)? * factor)?.to_dtype(dt)?);
            }
            Ok((x * factor)?)
        };
        let identity = (identity * rounded((self.cfg.per_layer_input as f64).sqrt(), dt))?;
        let context = scaled(context, factor)?;
        let sum = (self.block_norm(&context, Some(w), mini)? + identity)?;
        scaled(sum, std::f64::consts::FRAC_1_SQRT_2)
    }

    fn mini_prompt(&self, prompt: Prompt<'_>, batch: usize, tokens: usize, readouts: &[usize]) -> bool {
        self.metal_readout == Some(MetalPath::MiniReadout)
            && tokens <= Self::OMNI_LONG_LIMIT
            && !self.chunk_long
            && self.weights.get().varloop.is_none()
            && batch == 1
            && prompt.media.is_none()
            && prompt.padding.is_none()
            && readouts == [tokens - 1]
    }

    #[expect(clippy::too_many_arguments, reason = "validated prompt dimensions, continuation and stage execution")]
    fn step(
        &self,
        ids: &[u32],
        offset: usize,
        cache: &mut [OnStage<Vec<Option<Kv>>>],
        prompt: Prompt<'_>,
        readouts: &[usize],
        cache_next: bool,
        gates: &mut StageGates<'_>,
    ) -> Result<Tensor> {
        gates.switch_to(0)?;
        let batch = readouts.len();
        let media = prompt.media;
        ensure!(batch > 0 && !ids.is_empty() && ids.len().is_multiple_of(batch), "invalid Gemma batch");
        ensure!(media.is_none() || batch == 1, "media batches are separate");
        let n = ids.len() / batch;
        ensure!(readouts.iter().all(|pos| *pos < n), "Gemma batch readout bounds");
        if prompt.two_way || self.cfg.text_only {
            ensure!(offset == 0 && !cache_next, "Gemma two-way and recurrent prompts cannot be continued");
            if self.cfg.text_only {
                ensure!(readouts == [n - 1], "expected one whole, unpadded Gemma prompt");
            } else if prompt.padding.is_none() {
                ensure!(readouts.iter().all(|pos| *pos == n - 1), "expected unpadded Gemma prompts");
            }
            // Candle's CUDA RMSNorm uses signed 32-bit offsets.
            let mut width = (2 * self.cfg.hidden).max(self.cfg.layers.len() * self.cfg.per_layer_input);
            for layer in &self.cfg.layers {
                width = width.max(layer.intermediate).max(layer.heads * layer.head_dim);
            }
            if let Some(moe) = &self.cfg.moe {
                width = width.max(2 * moe.intermediate);
            }
            ensure!(n <= i32::MAX as usize / width, "Gemma whole prompt exceeds device indexing range");
        }
        let (mut x, ple) = {
            let dt = self.precision.compute();
            let mut indices = packed::Indices::new(ids);
            let mut x = self
                .weights
                .get()
                .embed
                .as_ref()
                .context("Gemma embedding missing on this stage")?
                .rows(&mut indices, &self.dev)?
                .to_dtype(dt)?
                .reshape((batch, n, self.cfg.hidden))?;
            x = (x * rounded((self.cfg.hidden as f64).sqrt(), dt))?;
            let mut ple_ids = Cow::Borrowed(ids);
            if let Some(media) = media {
                let mut parts = Vec::new();
                let mut cursor = 0;
                for span in &media.spans {
                    let end = span.start + span.features.dim(0)?;
                    if end <= offset || span.start >= offset + n {
                        continue;
                    }
                    let start = span.start.max(offset) - offset;
                    let stop = end.min(offset + n) - offset;
                    if cursor < start {
                        parts.push(x.narrow(1, cursor, start - cursor)?);
                    }
                    parts.push(
                        span.features
                            .narrow(0, offset + start - span.start, stop - start)?
                            .to_dtype(dt)?
                            .unsqueeze(0)?,
                    );
                    if self.cfg.per_layer_input > 0 {
                        ple_ids.to_mut()[start..stop].fill(self.cfg.pad_token);
                    }
                    cursor = stop;
                }
                if cursor < n {
                    parts.push(x.narrow(1, cursor, n - cursor)?);
                }
                if !parts.is_empty() {
                    x = Tensor::cat(&parts, 1)?;
                }
            }

            let ple = if let (Some(embed), Some(proj), Some(w)) =
                (&self.weights.get().ple_embed, &self.weights.get().ple_projection, &self.weights.get().ple_norm)
            {
                if matches!(ple_ids, Cow::Owned(_)) {
                    indices = packed::Indices::new(&ple_ids);
                }
                let shape = (batch, n, self.cfg.layers.len(), self.cfg.per_layer_input);
                let identity = embed.rows(&mut indices, &self.dev)?.to_dtype(dt)?.reshape(shape)?;
                let context = self.linear(&x, proj)?.reshape(shape)?;
                let factor = (self.cfg.hidden as f64).sqrt().recip();
                let mini = dt == DType::F16 && self.mini_prompt(prompt, batch, n, readouts);
                Some(self.layer_inputs(context, identity, w, factor, mini)?)
            } else {
                None
            };
            (x, ple)
        };
        #[cfg(feature = "cuda")]
        let mut from_device = self.device;
        for (index, stage) in self.stages().enumerate() {
            if index > 0 {
                #[cfg(feature = "cuda")]
                {
                    x = crate::transfer_activation(
                        gates,
                        index - 1,
                        (from_device, stage.device),
                        x,
                        &self.lineage,
                        self.transfers.as_deref(),
                    )?;
                }
                #[cfg(not(feature = "cuda"))]
                anyhow::bail!("Gemma layer split needs CUDA");
            }
            x = stage.layers(x, offset, cache[index].get_mut(), prompt, ple.as_ref(), cache_next, gates, readouts)?;
            if self.cfg.text_only {
                // VarLoop owns the final normalization because Compact also reads out pass one.
                return Ok(x);
            }
            #[cfg(feature = "cuda")]
            {
                from_device = stage.device;
            }
        }
        let last = self.following.last().unwrap_or(self);
        if n > 1 && x.dim(1)? == 1 {
            return last.decoder_norm(&x.squeeze(1)?, last.weights.get().norm.as_ref(), self.cfg.rms_eps);
        }
        let states: Vec<Tensor> = readouts
            .iter()
            .enumerate()
            .map(|(i, pos)| x.narrow(0, i, 1)?.narrow(1, *pos, 1)?.squeeze(1))
            .collect::<candle_core::Result<_>>()?;
        last.decoder_norm(&Tensor::cat(&states, 0)?, last.weights.get().norm.as_ref(), self.cfg.rms_eps)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one stage of the existing Gemma forward, preserving operation order"
    )]
    fn layers(
        &self,
        x: Tensor,
        offset: usize,
        cache: &mut [Option<Kv>],
        prompt: Prompt<'_>,
        ple: Option<&Tensor>,
        cache_next: bool,
        gates: &mut StageGates<'_>,
        readouts: &[usize],
    ) -> Result<Tensor> {
        let media = prompt.media;
        #[cfg(feature = "cuda")]
        let image_groups = media.filter(|m| m.groups.iter().any(Option::is_some));
        #[cfg(feature = "cuda")]
        let device_groups = if let Some(m) = image_groups {
            let groups = m
                .groups
                .iter()
                .map(|g| match g {
                    Some(id) => u32::try_from(*id).context("image group index exceeds u32"),
                    None => Ok(u32::MAX),
                })
                .collect::<Result<Vec<_>>>()?;
            Tensor::from_vec(groups, m.groups.len(), &self.dev)?
        } else {
            self.weights.get().empty_mask_group.clone()
        };
        let mask = AttentionMask {
            last_only: false,
            two_way: prompt.two_way,
            padding: prompt.padding,
            positions: None,
            groups: media.map_or(&[], |m| m.groups.as_slice()),
            #[cfg(feature = "cuda")]
            device_groups: &device_groups,
            #[cfg(feature = "cuda")]
            has_image_groups: image_groups.is_some(),
        };
        let mut rotations = Vec::new();
        // After the last KV producer, shared layers cannot change other tokens' keys or values.
        let (batch, tokens, _) = x.dims3()?;
        // Two-way prompts use at most 4096 keys. Causal chunks also have a
        // prefix, so bound their global score tiles separately below.
        let mini = self.mini_prompt(prompt, batch, tokens, readouts);
        // One causal sequence per chunk. Only producers populate the cache.
        let omni = self.ops.is_omni() || mini;
        let document = omni && !prompt.two_way && batch == 1 && readouts == [tokens - 1] && (offset > 0 || cache_next);
        let document_cache = document
            && media.is_none()
            && prompt.total_tokens > 2 * self.ops.prefill_chunk()
            && prompt.total_tokens <= Self::OMNI_DOCUMENT_LIMIT;
        // Once every K/V source has run, the remaining layers only update the
        // selected query. They still attend to the full prompt at its original positions.
        let collapse = ((omni && (prompt.two_way || document))
            || (self.metal_readout == Some(MetalPath::NanoReadout)
                && prompt.two_way
                && batch == 1
                && tokens <= self.cfg.sliding_window))
            && media.is_none()
            && (2..=Self::OMNI_LONG_LIMIT).contains(&tokens)
            && self.range.len() == self.cfg.layers.len();
        let last_kv = if collapse { self.cfg.layers.iter().rposition(|c| !c.shared_kv) } else { None };
        let nano_mask = if self.metal_readout == Some(MetalPath::NanoReadout)
            && collapse
            && offset == 0
            && prompt.padding.is_none()
        {
            let mut rows = vec![f32::NEG_INFINITY; tokens * tokens];
            for (i, row) in rows.chunks_exact_mut(tokens).enumerate() {
                row[..=i].fill(0.0);
            }
            Some(Tensor::from_vec(rows, (tokens, 1, tokens), &self.dev)?)
        } else {
            None
        };
        let window = self.cfg.sliding_window;
        let end = offset + tokens;
        // Share one [batch, 1, 1, keys] mask across all reduced sliding layers.
        // When every live prefix fits the window, right padding alone suffices.
        let mini_readout = mini && x.dtype() == DType::F16;
        let mut readout_kv = [None, None];
        let last_window =
            if !mini_readout && prompt.two_way && last_kv.is_some() && readouts.iter().any(|&last| last >= window) {
                let mut rows = vec![f32::NEG_INFINITY; batch * tokens];
                for (row, &last) in rows.chunks_exact_mut(tokens).zip(readouts) {
                    let end = last + 1;
                    row[end.saturating_sub(window)..end].fill(0.0);
                }
                Some(Tensor::from_vec(rows, (batch, 1, 1, tokens), &self.dev)?)
            } else {
                None
            };
        let mut short_ple = None;
        let mut positions_ro = Vec::new();

        // A model without cross-layer KV sharing needs no completed layer's KV in this
        // forward. Only an actual continuation chunk needs the cache after step returns.
        let discard_kv = self.discard_unused_kv();
        let mut active: Vec<Option<Kv>> = vec![None; self.cfg.layers.len()];
        let vl = self.weights.get().varloop.as_ref();
        let mut run = |i: usize,
                       pass: usize,
                       mut x: Tensor,
                       feedback: Option<&varloop::Feedback<'_>>,
                       workset: Option<&mut varloop::Workset>|
         -> Result<Tensor> {
            let c = &self.cfg.layers[self.range.start + i];
            let l = &self.weights.get().layers[i];
            let (batch, n, _) = x.dims3()?;
            let update = LayerUpdate::new(vl, i, pass, feedback);
            let positions = feedback.and_then(|f| f.positions());
            if feedback.is_some_and(varloop::Feedback::starts_workset) {
                // Reselection changes positions without changing the sparse length. The full prompt is
                // strictly longer, so its tables survive for the coda and no old sparse tables accumulate.
                rotations.retain(|r: &Rotary| r.cos.dims()[1] != n);
            }
            let reduced = !positions_ro.is_empty();
            let rotary = if reduced {
                self.rotary(batch, c, 0, Some(&positions_ro), &mut rotations, mini)?
            } else {
                self.rotary(n, c, offset, positions, &mut rotations, mini)?
            };
            // Mini's last KV producer and VarLoop's final coda need just
            // the last query. Both must still project every key and value.
            let last_query = mini && Some(i) == last_kv;
            let readout = last_query || (self.chunk_long && i + 1 == self.cfg.layers.len());
            let first = if readout { n - 1 } else { 0 };
            let normalize = |v: &Tensor| self.block_norm(v, Some(&l.input_norm), mini);
            let [q, k, v] = match feedback {
                Some(f) => f.qkv(&x, normalize)?,
                None => {
                    let input = normalize(&x)?;
                    [input.clone(), input.clone(), input]
                }
            };
            // Feedback mixes Q, K and V independently. On readout only K and V share an input.
            let mut shared = (feedback.is_none() && !c.shared_kv).then(packed::SharedInput::default);
            let query = if readout {
                self.project(&q.narrow(1, first, 1)?, &l.q, &update, Projection::Q, None)?
            } else {
                self.project(&q, &l.q, &update, Projection::Q, shared.as_mut())?
            }
            .reshape((batch, n - first, c.heads, c.head_dim))?;
            drop(q);
            let query = if reduced {
                self.rotate(&query.reshape((1, batch, c.heads, c.head_dim))?, Some(&l.q_norm), rotary, 0, mini)?
                    .reshape(query.shape())?
            } else {
                self.compact_blocks(query, 1024, |part, start| {
                    self.rotate(part, Some(&l.q_norm), rotary, first + start, mini)
                })?
            };
            // From the third chunk onward concatenation would repeatedly copy past rows.
            let global_cache = document_cache && !c.sliding && c.head_dim == 512 && c.kv_heads <= 2;
            let kv = if c.shared_kv {
                active[c.kv_source].as_ref().context("Gemma KV producer not run")?.clone()
            } else {
                let key = self
                    .project(&k, l.k.as_ref().context("Gemma key weight")?, &update, Projection::K, shared.as_mut())?
                    .reshape((batch, n, c.kv_heads, c.head_dim))?;
                let value = match &l.v {
                    Some(w) => self.project(&v, w, &update, Projection::V, shared.as_mut())?.reshape(key.shape())?,
                    None => key.clone(),
                };
                #[cfg(feature = "cuda")]
                drop(shared);
                let key = self.rotate(&key, l.k_norm.as_ref(), rotary, 0, mini)?;
                let value = self.block_norm(&value, None, mini)?;
                if global_cache {
                    Kv::append_document(&mut cache[i], &key, &value, offset, prompt.total_tokens)?
                } else if let Some(past) = &cache[i] {
                    Kv {
                        k: Tensor::cat(&[&past.k, &key], 1)?,
                        v: Tensor::cat(&[&past.v, &value], 1)?,
                        start: past.start,
                    }
                } else {
                    Kv { k: key, v: value, start: offset }
                }
            };
            drop((k, v));
            // The final producer has already appended its global KV. Nothing
            // consumes the hidden state of an intermediate Mini chunk.
            if last_query && global_cache && cache_next {
                gates.checkpoint()?;
                return Ok(x.narrow(1, first, 1)?);
            }
            let kv = match workset {
                Some(w) => w.update(i, &query, kv, feedback)?,
                None => kv,
            };
            let last_only = reduced || last_query;
            let padding = if last_only && c.sliding { last_window.as_ref().or(mask.padding) } else { mask.padding };
            let mask = AttentionMask { positions, padding, last_only, ..mask };
            if readout && n > 1 {
                // A narrow view alone would keep the whole residual live through attention.
                x = x.narrow(1, first, 1)?.force_contiguous()?;
            }
            let position = if reduced && document { offset + readouts[0] } else { offset + first };
            let attended = if mini_readout && last_only {
                ReadoutKv::attend(&mut readout_kv[usize::from(c.sliding)], &query, &kv, c, window)?
            } else if mini && !last_only && (c.sliding || end <= Self::OMNI_DOCUMENT_LIMIT) {
                let span = if c.sliding { Some(window) } else { (!prompt.two_way).then_some(end) };
                Self::mini_attention(&query, &kv, offset, span)?
            } else if let Some(mask) = nano_mask.as_ref().filter(|_| !reduced && c.kv_heads == 1 && c.heads == 8) {
                Self::nano_attention(&query, &kv, c.sliding, mask)?
            } else {
                self.attention(&query, &kv, c, position, &mask, &l.head_map)?
            };
            drop(query);
            if c.shared_kv || !cache_next {
                cache[i] = None;
            } else if !global_cache {
                let len = kv.k.dim(1)?;
                let keep = if c.sliding { len.min(window.saturating_sub(1)) } else { len };
                let skip = len - keep;
                let copy_tail = document_cache && prompt.total_tokens > Self::OMNI_INITIAL_KV && skip > 0 && keep > 0;
                let retain = |x: &Tensor| {
                    let tail = x.narrow(1, skip, keep)?;
                    if copy_tail {
                        // A contiguous sliding window view still keeps the entire chunk alive.
                        tail.force_contiguous()
                    } else {
                        tail.contiguous()
                    }
                };
                cache[i] = Some(Kv { k: retain(&kv.k)?, v: retain(&kv.v)?, start: kv.start + skip });
            }
            if !discard_kv && self.cfg.layers.iter().any(|other| other.shared_kv && other.kv_source == i) {
                active[i] = Some(kv);
            } else {
                drop(kv);
            }
            let attended = if Some(i) == last_kv {
                let indices = readouts.iter().enumerate().map(|(r, &p)| (r * tokens + p) as u32).collect::<Vec<_>>();
                let indices = Tensor::from_vec(indices, batch, &self.dev)?;
                let select = |t: &Tensor| -> Result<Tensor> {
                    let mut shape = t.dims().to_vec();
                    shape[1] = 1;
                    Ok(t.flatten(0, 1)?.index_select(&indices, 0)?.reshape(shape)?)
                };
                positions_ro.extend(readouts.iter().map(|&p| (offset + p) as u32));
                rotations.clear();
                short_ple = ple.map(select).transpose()?;
                if last_query {
                    attended
                } else {
                    x = select(&x)?;
                    select(&attended)?
                }
            } else {
                attended
            };
            let attn = self.project(&attended, &l.o, &update, Projection::O, None)?;
            drop(attended);
            x = self.residual(&x, &attn, &l.post_attn_norm, mini)?;
            drop(attn);
            x = self.finish_layer(x, i, &update, feedback, short_ple.as_ref().or(ple), mini)?;
            gates.checkpoint()?;
            Ok(x)
        };
        // Intermediate chunks only populate the cache. Their returned
        // hidden state is discarded by read_prompt before the final readout.
        let layers = if cache_next { last_kv.map(|i| i + 1) } else { None }.unwrap_or(self.range.len());
        match vl {
            Some(vl) => vl.forward(self, x, prompt.codes, run),
            None => (0..layers).try_fold(x, |h, i| run(i, 0, h, None, None)),
        }
    }

    fn read_prompt(
        &self,
        ids: &[u32],
        codes: &[u32],
        media: Option<&MediaPrompt>,
        two_way: bool,
        gates: &mut StageGates<'_>,
    ) -> Result<Vec<f32>> {
        ensure!(
            !ids.is_empty()
                && !codes.is_empty()
                && ids.len() <= self.cfg.max_positions
                && ids.iter().chain(codes).all(|id| (*id as usize) < self.cfg.vocab),
            "Gemma token/context bounds"
        );
        let mut cache = self
            .stages()
            .map(|s| OnStage::new(&s.dev, true, &self.lineage.health, vec![None; s.range.len()]))
            .collect::<Vec<_>>();
        let mut hidden = None;
        let mut offset = 0;
        while offset < ids.len() {
            let mut end = if two_way || self.cfg.text_only {
                ids.len()
            } else {
                (offset + self.ops.prefill_chunk()).min(ids.len())
            };
            if let Some(media) = media.filter(|_| self.cfg.unified) {
                // A bidirectional image block cannot cross a continuation boundary.
                if let Some(group) = media.groups[end - 1] {
                    while media.groups.get(end) == Some(&Some(group)) {
                        end += 1;
                    }
                }
            }
            hidden = Some(self.step(
                &ids[offset..end],
                offset,
                &mut cache,
                Prompt { media, two_way, codes, padding: None, total_tokens: ids.len() },
                &[end - offset - 1],
                end < ids.len(),
                gates,
            )?);
            offset = end;
        }
        self.following.last().unwrap_or(self).readout_hidden(&hidden.context("Gemma empty prompt")?, codes)
    }

    fn code_logits(&self, h: &Tensor, codes: &[u32]) -> Result<Tensor> {
        let h = h.to_dtype(DType::F32)?;
        let head = self
            .weights
            .get()
            .embed
            .as_ref()
            .context("Gemma embedding missing on this stage")?
            .rows(&mut packed::Indices::new(codes), &self.dev)?
            .to_dtype(DType::F32)?;
        Ok(((h.matmul(&head.t()?)? / self.cfg.softcap)?.tanh()? * self.cfg.softcap)?)
    }

    fn readout_hidden(&self, h: &Tensor, codes: &[u32]) -> Result<Vec<f32>> {
        let mut logits: Vec<f32> = self.code_logits(h, codes)?.squeeze(0)?.to_vec1()?;
        ensure!(logits.iter().all(|v| v.is_finite()), "non-finite Gemma code logits");
        if self.readout == Readout::Bf16Rounded {
            for v in &mut logits {
                *v = half::bf16::from_f32(*v).to_f32();
            }
        }
        Ok(logits)
    }

    fn discard_unused_kv(&self) -> bool {
        self.cfg.text_only
            || ((self.optimized() || self.two_way.is_some()) && self.cfg.layers.iter().all(|c| !c.shared_kv))
    }

    /// Two-way rows have already been validated as complete prompts. Only causal rows need reconstruction.
    fn prompt_ids(row: &Packed, last: usize) -> Result<Cow<'_, [u32]>> {
        if row.two_way {
            return Ok(Cow::Borrowed(&row.ids));
        }
        ensure!(last < row.ids.len(), "invalid Gemma readout position");
        let node = row.node[last];
        let mut ids = Vec::new();
        for i in 0..=last {
            if row.is_ancestor_or_self(row.node[i], node) {
                ensure!(row.pos[i] as usize == ids.len(), "non-contiguous Gemma prompt positions");
                ids.push(row.ids[i]);
            }
        }
        Ok(Cow::Owned(ids))
    }

    fn two_way_alignment(&self) -> usize {
        if self.ops.is_omni() {
            64
        } else {
            1
        }
    }

    fn read_batch(
        &self,
        prompts: &[(&[u32], &[u32])],
        two_way: bool,
        gates: &mut StageGates<'_>,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(!prompts.is_empty() && prompts.len() <= 32, "Gemma batch size");
        let alignment = if two_way {
            self.two_way_alignment()
        } else if self.optimized() {
            8
        } else {
            32
        };
        let longest = prompts.iter().map(|(ids, _)| ids.len()).max().context("empty Gemma batch")?;
        let padded = longest.div_ceil(alignment) * alignment;
        let n = if two_way && padded > self.cfg.max_positions { longest } else { padded };
        ensure!(
            n > 0
                && n <= 512
                && n <= self.cfg.max_positions
                && prompts.len() * n <= 8192
                && prompts.iter().all(|(ids, codes)| !ids.is_empty()
                    && !codes.is_empty()
                    && ids.iter().chain(*codes).all(|id| (*id as usize) < self.cfg.vocab)),
            "Gemma bucket batch bounds"
        );
        let mut ids = Vec::with_capacity(prompts.len() * n);
        let mut readouts = Vec::with_capacity(prompts.len());
        for (tokens, _) in prompts {
            ids.extend_from_slice(tokens);
            readouts.push(tokens.len() - 1);
            ids.resize(readouts.len() * n, self.cfg.pad_token);
        }
        let mut cache = self
            .stages()
            .map(|s| OnStage::new(&s.dev, true, &self.lineage.health, vec![None; s.range.len()]))
            .collect::<Vec<_>>();
        let padding = if two_way && readouts.iter().any(|&last| last + 1 < n) {
            let mut mask = vec![0f32; ids.len()];
            for (row, &last) in mask.chunks_exact_mut(n).zip(&readouts) {
                row[last + 1..].fill(f32::NEG_INFINITY);
            }
            Some(Tensor::from_vec(mask, (prompts.len(), 1, 1, n), &self.dev)?)
        } else {
            None
        };
        let prompt = Prompt { two_way, padding: padding.as_ref(), ..Prompt::default() };
        let hidden = self.step(&ids, 0, &mut cache, prompt, &readouts, false, gates)?;
        prompts
            .iter()
            .enumerate()
            .map(|(i, (_, codes))| {
                self.following.last().unwrap_or(self).readout_hidden(&hidden.narrow(0, i, 1)?, codes)
            })
            .collect()
    }
    fn letter_logits_on(
        &self,
        rows: &[&Packed],
        letters: &[&[Vec<u32>]],
        gates: &mut StageGates<'_>,
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        ensure!(rows.len() == letters.len(), "Gemma row/readout count mismatch");
        let mut out: Vec<Vec<Vec<f32>>> = letters.iter().map(|row| vec![Vec::new(); row.len()]).collect();
        let mut jobs = Vec::new();
        let mut singles = std::collections::BTreeMap::<usize, Vec<(usize, usize)>>::new();
        // The two-way padding mask belongs to the first device and cannot follow a layer split.
        let batch_two_way = self.optimized() && self.following.is_empty();
        for (row_index, (row, codes)) in rows.iter().zip(letters).enumerate() {
            ensure!(
                row.ids.len() == row.node.len() && row.ids.len() == row.pos.len() && row.last.len() == codes.len(),
                "invalid packed Gemma row"
            );
            ensure!(
                !row.parent.is_empty()
                    && row.parent[0] == -1
                    && row.parent.iter().enumerate().skip(1).all(|(i, p)| *p >= 0 && (*p as usize) < i),
                "invalid Gemma tree parents"
            );
            ensure!(row.node.iter().all(|n| (*n as usize) < row.parent.len()), "invalid Gemma block id");
            if row.two_way {
                let limits = self.two_way.context("two-way input requires a two-way Gemma model")?;
                ensure!(
                    !row.ids.is_empty()
                        && row.ids.len() <= limits.max_prompt.min(limits.max_record)
                        && row.last == [row.ids.len() - 1]
                        && row.parent.len() == 1
                        && row.pos.iter().enumerate().all(|(i, &pos)| pos as usize == i),
                    "expected one complete prompt within Gemma two-way limits"
                );
            }
            for (code_index, (&last, codes)) in row.last.iter().zip(*codes).enumerate() {
                let ids = Self::prompt_ids(row, last)?;
                if self.cfg.text_only || ids.len() > 512 || (row.two_way && !batch_two_way) {
                    // Keep coordinates into the borrowed packed rows, rather than retaining
                    // one full copy of a potentially large state for every question.
                    singles.entry(ids.len()).or_default().push((row_index, code_index));
                } else {
                    jobs.push((row_index, code_index, ids, codes.as_slice()));
                }
            }
        }
        let mut lengths = std::collections::BTreeMap::<(bool, usize), Vec<usize>>::new();
        for (index, (row, _, ids, _)) in jobs.iter().enumerate() {
            let both = rows[*row].two_way;
            let bucket = if both { 64 } else { 32 };
            lengths.entry((both, ids.len().div_ceil(bucket) * bucket)).or_default().push(index);
        }
        for ((two_way, len), indexes) in lengths {
            let budget = if two_way { 2048 } else { 8192 };
            for indexes in indexes.chunks(32.min(budget / len.max(1))) {
                let prompts: Vec<(&[u32], &[u32])> = indexes
                    .iter()
                    .map(|index| {
                        let (_, _, ids, codes) = &jobs[*index];
                        (ids.as_ref(), *codes)
                    })
                    .collect();
                for (&index, logits) in indexes.iter().zip(self.read_batch(&prompts, two_way, gates)?) {
                    let (row, code, _, _) = &jobs[index];
                    out[*row][*code] = logits;
                }
            }
        }
        // Run long, reference and recurrent prompts individually, in length and input order.
        for indexes in singles.values() {
            for &(row, code) in indexes {
                let prompt = rows[row];
                let ids = Self::prompt_ids(prompt, prompt.last[code])?;
                out[row][code] = self.read_prompt(&ids, &letters[row][code], None, prompt.two_way, gates)?;
            }
        }
        Ok(out)
    }
    fn media_logits_on(
        &self,
        prompts: &[&[u32]],
        codes: &[&[u32]],
        mapping: Option<&[&[usize]]>,
        gates: &mut StageGates<'_>,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(prompts.len() == codes.len(), "media prompt/code counts differ");
        ensure!(mapping.is_none_or(|m| m.len() == prompts.len()), "asset mapping count differs");
        let encoded = self.media_slot.as_ref().context("media session not started")?.get();
        let mut output = Vec::with_capacity(prompts.len());
        let both = self.two_way.map(|limits| basal_core::pack::two_way_rows(prompts, &limits));
        for (prompt_index, (ids, codes)) in prompts.iter().zip(codes).enumerate() {
            gates.switch_to(0)?;
            let mut spans = Vec::new();
            let mut groups = vec![None; ids.len()];
            let mut cursor = 0;
            let order = mapping.map(|m| m[prompt_index]);
            let count = order.map_or(encoded.len(), |v| v.len());
            let mut expected = 0usize;
            for group in 0..count {
                let index = order.map_or(group, |v| v[group]);
                let (kind, features) = encoded.get(index).context("invalid asset image index")?;
                let id = match kind {
                    basal_core::media::Kind::Image => self.cfg.image_token,
                    basal_core::media::Kind::Audio => self.cfg.audio_token,
                };
                let start = ids[cursor..]
                    .iter()
                    .position(|token| *token == id)
                    .map(|i| i + cursor)
                    .context("media token span missing")?;
                let len = features.dim(0)?;
                expected += len;
                ensure!(
                    len > 0 && start + len <= ids.len() && ids[start..start + len].iter().all(|token| *token == id),
                    "media token/embedding counts differ"
                );
                if self.cfg.unified && *kind == basal_core::media::Kind::Image {
                    // Upstream treats a contiguous run of image placeholders as one attention block.
                    let block =
                        self.two_way.and_then(|_| start.checked_sub(1)).and_then(|i| groups[i]).unwrap_or(group);
                    groups[start..start + len].fill(Some(block));
                }
                spans.push(MediaSpan { start, features: features.clone() });
                cursor = start + len;
            }
            ensure!(
                ids.iter().filter(|id| **id == self.cfg.image_token || **id == self.cfg.audio_token).count()
                    == expected,
                "extra media placeholders in the state/question"
            );
            let prompt = OnStage::new(&self.dev, true, &self.lineage.health, MediaPrompt { spans, groups });
            let two_way = both.as_ref().is_some_and(|values| values[prompt_index]);
            output.push(self.read_prompt(ids, codes, Some(prompt.get()), two_way, gates)?);
        }
        Ok(output)
    }
    fn encoder_dtype(&self) -> DType {
        if self.dev.is_metal() || self.precision == Precision::F32 {
            DType::F32
        } else {
            DType::BF16
        }
    }

    fn begin_media_on(&mut self, media: &basal_core::media::ProcessedMedia, gates: &mut StageGates<'_>) -> Result<()> {
        gates.switch_to(0)?;
        let encoders = self.weights.get().encoders.as_ref().context("media encoders not enabled")?;
        let mut encoded = Vec::with_capacity(media.items.len());
        for item in &media.items {
            let values = match item {
                basal_core::media::Input::Image(x) => &x.patches,
                basal_core::media::Input::Audio(x) => &x.features,
            };
            ensure!(values.iter().all(|v| v.is_finite()), "non-finite media features");
            // background work may stop or yield between encoder blocks; online classes keep one checkpoint per item
            let mut between_blocks = || gates.background_checkpoint();
            let features =
                encoders.encode(item, self.encoder_dtype(), &self.dev, self.attention_dtype, &mut between_blocks)?;
            encoded.push((item.kind(), features));
            gates.checkpoint()?;
        }
        self.media_slot = Some(OnStage::new(&self.dev, true, &self.lineage.health, encoded));
        Ok(())
    }
}

/// One `GemmaBackend::step` for the device work bound: `batch` rows of `tokens`, after `past` cached positions.
#[derive(Clone, Copy)]
struct StepWork {
    batch: u64,
    tokens: u64,
    past: u64,
    /// More chunks follow (the K/V cache is kept).
    cache_next: bool,
    /// Media positions in the step (span features cast to the compute dtype).
    media_tokens: u64,
    /// Letter ids of one readout.
    codes: u64,
}

impl GemmaBackend {
    fn bytes(dtype: DType) -> u64 {
        dtype.size_in_bytes() as u64
    }

    /// `decoder_norm` of `n` elements: the larger of the fused FP16 path (contiguous copy, output) and `norm`
    /// (f32 copy, reduction or squares, mean, two products, cast).
    fn norm_work(&self, t: &mut crate::Tally, n: u64) {
        t.add_n(5, crate::prod(&[n, 4]));
        t.add(crate::prod(&[n, Self::bytes(self.precision.compute())]));
    }

    /// `GemmaBackend::linear` on `rows` rows: the contiguous input copy, the weight widened to the compute dtype when
    /// stored in another one (one at a time), the output and, on the per-row fallback, the concatenation.
    fn linear_work(&self, t: &mut crate::Tally, rows: u64, out: u64, input: u64) {
        let e = Self::bytes(self.precision.compute());
        t.add(crate::prod(&[rows, input, e]));
        if self.precision.storage() != self.precision.compute() {
            t.add(crate::prod(&[out, input, e]));
        }
        t.add_n(2, crate::prod(&[rows, out, e]));
    }

    /// One score tile of `GemmaBackend::attention` / `attention_long` over `groups` matrices: the query slice, the
    /// scores in the attention dtype, their f32 copy, the probabilities (with the dense mask and its sum outside
    /// CUDA), their cast, the value product and its cast. The caller counts the accumulated output.
    fn tile_work(&self, t: &mut crate::Tally, groups: u64, len: u64, keys: u64, hd: u64) {
        let (e, ea) = (Self::bytes(self.precision.compute()), Self::bytes(self.attention_dtype));
        t.add(crate::prod(&[groups, len, hd, ea]));
        t.add(crate::prod(&[groups, len, keys, ea]));
        t.add_n(2, crate::prod(&[groups, len, keys, 4]));
        if !(cfg!(feature = "cuda") && self.dev.is_cuda()) {
            t.add(crate::prod(&[len, keys, 4]));
            t.add(crate::prod(&[groups, len, keys, 4]));
        }
        t.add(crate::prod(&[groups, len, keys, ea]));
        t.add(crate::prod(&[groups, len, hd, ea]));
        t.add(crate::prod(&[groups, len, hd, e]));
    }

    /// For models covered by `device_work_bound`, score tiles use at most 128 MiB when a query row fits.
    /// Two-way models (including both Omni tile budgets) return Unknown before reaching this estimate.
    fn attention_work(&self, b: u64, n: u64, keys: u64, c: &GemmaLayerConfig) -> crate::Tally {
        let (e, ea) = (Self::bytes(self.precision.compute()), Self::bytes(self.attention_dtype));
        let (heads, kvh, hd) = (c.heads as u64, c.kv_heads as u64, c.head_dim as u64);
        let mut t = crate::Tally::default();
        if b == 1 && keys > Self::LONG_PROMPT as u64 {
            // attention_long: one output, one K/V head at a time, and the current tile
            // including the transposed result copied into the output.
            let group = heads / kvh.max(1);
            t.add(crate::prod(&[n, heads, hd, e]));
            t.add_n(4, crate::prod(&[keys, hd, ea]));
            let tile = (QUERY_TILE as u64).min((128u64 << 20) / crate::prod(&[keys, group, 4]).max(1)).max(1);
            let len = tile.min(n);
            self.tile_work(&mut t, group, len, keys, hd);
            t.add(crate::prod(&[group, len, hd, e]));
            // An earlier continuation step may still expand all GQA heads at the threshold.
            let limit = Self::LONG_PROMPT as u64;
            return t.peak(self.attention_work(1, n.min(limit), limit, c));
        }
        if cfg!(feature = "cuda") && self.dev.is_cuda() && self.optimized() {
            // attention_pack: K and V with GQA heads repeated, Q, all f32; contiguous copies of the inputs
            t.add_n(2, crate::prod(&[b, heads, keys, hd, 4]));
            t.add(crate::prod(&[b, heads, n, hd, 4]));
            t.add_n(2, crate::prod(&[b, keys, kvh, hd, e]));
            t.add(crate::prod(&[b, n, heads, hd, e]));
        } else {
            // attention_inputs: K (gather, contiguous permute, cast, transposed copy), V (gather, permute, cast),
            // Q (permute, cast)
            t.add_n(4, crate::prod(&[b, heads, keys, hd, e]));
            t.add_n(3, crate::prod(&[b, heads, keys, hd, ea]));
            t.add(crate::prod(&[b, heads, n, hd, e]));
            t.add(crate::prod(&[b, heads, n, hd, ea]));
        }
        let tile = (QUERY_TILE as u64).min((128u64 << 20) / crate::prod(&[keys, heads, b, 4]).max(1)).max(1);
        self.tile_work(&mut t, b * heads, tile.min(n), keys, hd);
        // accumulated tiles, their concatenation, the contiguous permute
        t.add_n(3, crate::prod(&[b, heads, n, hd, e]));
        t
    }

    /// Transient device bytes of one `step` on this stage (`first`: embedding, per-layer inputs and media spans;
    /// `last`: readout). Every tensor of one layer iteration is counted as live until its end; the residual
    /// stream, the per-layer inputs, rotation tables, the K/V cache (before and after) and, when kept, every
    /// layer's K/V of the forward are counted for the whole step.
    fn step_work(&self, first: bool, last: bool, w: StepWork) -> crate::Tally {
        let cfg = &self.cfg;
        let (e, st) = (Self::bytes(self.precision.compute()), Self::bytes(self.precision.storage()));
        let (b, n) = (w.batch, w.tokens);
        let t_rows = b.saturating_mul(n);
        let h = cfg.hidden as u64;
        let window = cfg.sliding_window.saturating_sub(1) as u64;
        let discard = self.discard_unused_kv();
        let layers = &cfg.layers[self.range.clone()];
        let mut t = crate::Tally::default();
        if self.table_offload() {
            // Token, PLE and code gathers run in sequence. Allow a BF16 tile and its FP16 cast
            // alongside the selected rows counted below.
            t.add_n(2, offload::TILE_BYTES as u64);
        }
        if first {
            // ids, embedding rows, cast, scaled; media span casts and concatenation; per-layer-input ids
            t.add(crate::prod(&[t_rows, 4]));
            t.add(crate::prod(&[t_rows, h, st]));
            t.add_n(2, crate::prod(&[t_rows, h, e]));
            if w.media_tokens > 0 {
                t.add(crate::prod(&[w.media_tokens, h, e]));
                t.add(crate::prod(&[t_rows, h, e]));
            }
            t.add(crate::prod(&[t_rows, 4]));
            if self.weights.get().ple_embed.is_some() {
                let lp = (cfg.layers.len() as u64).saturating_mul(cfg.per_layer_input as u64);
                t.add(crate::prod(&[t_rows, lp, st]));
                t.add_n(2, crate::prod(&[t_rows, lp, e]));
                self.linear_work(&mut t, t_rows, lp, h);
                t.add(crate::prod(&[t_rows, lp, e]));
                self.norm_work(&mut t, t_rows * lp);
                t.add_n(2, crate::prod(&[t_rows, lp, e]));
            }
        } else {
            // the activation received from the previous stage (`transfer_activation`, f16)
            t.add(crate::prod(&[t_rows, h, 2]));
        }
        // image groups for the masks; the residual stream
        t.add(crate::prod(&[t_rows, 4]));
        t.add(crate::prod(&[t_rows, h, e]));
        // rotation tables per distinct (head dim, theta, fraction): f32 cos/sin and their casts, per position
        let mut rotary: Vec<(usize, u64, u64)> = Vec::new();
        for c in layers {
            let key = (c.head_dim, c.rope_theta.to_bits(), c.rotary_fraction.to_bits());
            if !rotary.contains(&key) {
                rotary.push(key);
                t.add_n(2, crate::prod(&[n, c.head_dim as u64, 4]));
                t.add_n(2, crate::prod(&[n, c.head_dim as u64, e]));
            }
        }
        let past_of = |c: &GemmaLayerConfig| if c.sliding && !c.shared_kv { w.past.min(window) } else { w.past };
        for c in layers.iter().filter(|c| !c.shared_kv) {
            let hk = (c.kv_heads * c.head_dim) as u64;
            let past = past_of(c);
            let keys = past + n;
            // the cache of the previous chunk, the cache kept for the next one, the K/V kept for sharing layers
            t.add_n(2, crate::prod(&[b, past, hk, e]));
            if !discard || w.cache_next {
                let keep = if c.sliding { keys.min(window) } else { keys };
                t.add_n(2, crate::prod(&[b, keep, hk, e]));
            }
            if !discard {
                t.add_n(2, crate::prod(&[b, keys, hk, e]));
            }
        }
        let ple = self.weights.get().layers.first().is_some_and(|l| l.ple_gate.is_some());
        let mut layer_peak = crate::Tally::default();
        for c in layers {
            let (hq, hk) = ((c.heads * c.head_dim) as u64, (c.kv_heads * c.head_dim) as u64);
            let i = c.intermediate as u64;
            // shared K/V come from an earlier layer of any kind: bound them by the full length
            let keys = past_of(c) + n;
            let mut l = crate::Tally::default();
            self.norm_work(&mut l, t_rows * h);
            self.linear_work(&mut l, t_rows, hq, h);
            self.norm_work(&mut l, t_rows * hq);
            l.add_n(5, crate::prod(&[t_rows, hq, e]));
            if !c.shared_kv {
                self.linear_work(&mut l, t_rows, hk, h);
                self.linear_work(&mut l, t_rows, hk, h);
                self.norm_work(&mut l, t_rows * hk);
                l.add_n(5, crate::prod(&[t_rows, hk, e]));
                self.norm_work(&mut l, t_rows * hk);
                l.add_n(2, crate::prod(&[b, keys, hk, e]));
            }
            l = l.plus(self.attention_work(b, n, keys, c));
            self.linear_work(&mut l, t_rows, h, hq);
            self.norm_work(&mut l, t_rows * h);
            l.add(crate::prod(&[t_rows, h, e]));
            self.norm_work(&mut l, t_rows * h);
            self.linear_work(&mut l, t_rows, i, h);
            self.linear_work(&mut l, t_rows, i, h);
            l.add_n(3, crate::prod(&[t_rows, i, e]));
            self.linear_work(&mut l, t_rows, h, i);
            self.norm_work(&mut l, t_rows * h);
            l.add(crate::prod(&[t_rows, h, e]));
            if ple {
                let p = cfg.per_layer_input as u64;
                self.linear_work(&mut l, t_rows, p, h);
                l.add_n(2, crate::prod(&[t_rows, p, e]));
                self.linear_work(&mut l, t_rows, h, p);
                self.norm_work(&mut l, t_rows * h);
                l.add(crate::prod(&[t_rows, h, e]));
            }
            // layer scale (contiguous copy, output)
            l.add_n(2, crate::prod(&[t_rows, h, e]));
            layer_peak = layer_peak.peak(l);
        }
        t = t.plus(layer_peak);
        if last {
            // readout states, final norm, one readout at a time (f32 state, code rows and their f32 copy, logits)
            t.add(crate::prod(&[b, h, e]));
            self.norm_work(&mut t, b * h);
            t.add(crate::prod(&[h, 4]));
            t.add(crate::prod(&[w.codes, h, st]));
            t.add(crate::prod(&[w.codes, h, 4]));
            t.add_n(5, crate::prod(&[w.codes, 4]));
        }
        t
    }
}

impl Backend for GemmaBackend {
    fn media_kinds(&self) -> Vec<basal_core::media::Kind> {
        if self.processor.is_some() {
            let mut kinds = vec![basal_core::media::Kind::Image];
            if self.cfg.audio.is_some() {
                kinds.push(basal_core::media::Kind::Audio);
            }
            kinds
        } else {
            vec![]
        }
    }
    fn prepare_media(&self, entries: &Value, detail: &str) -> Result<Arc<basal_core::media::ProcessedMedia>> {
        Ok(Arc::new(self.processor.as_ref().context("media not enabled")?.process(entries, detail)?))
    }
    fn begin_media(&mut self, media: &basal_core::media::ProcessedMedia) -> Result<()> {
        ensure!(!self.lineage.health.is_lost(), crate::LOST);
        self.media_slot = None;
        let owners = self.owners();
        let mut gates = StageGates::new(&owners);
        let result = self.begin_media_on(media, &mut gates);
        gates.end(result)
    }
    fn end_media(&mut self) {
        self.media_slot = None;
    }
    fn media_logits(&mut self, prompts: &[&[u32]], codes: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        ensure!(!self.lineage.health.is_lost(), crate::LOST);
        let owners = self.owners();
        let mut gates = StageGates::new(&owners);
        let result = self.media_logits_on(prompts, codes, None, &mut gates);
        gates.end(result)
    }
    fn asset_logits(&mut self, prompts: &[&[u32]], codes: &[&[u32]], order: &[&[usize]]) -> Result<Vec<Vec<f32>>> {
        ensure!(!self.lineage.health.is_lost(), crate::LOST);
        let owners = self.owners();
        let mut gates = StageGates::new(&owners);
        let result = self.media_logits_on(prompts, codes, Some(order), &mut gates);
        gates.end(result)
    }
    fn describe(&self) -> Value {
        let metal = self.dev.is_metal();
        let mut description = json!({"backend":if metal {"metal"} else {"cuda"}, "device": self.device, "architecture":if self.cfg.unified {"gemma4_unified"} else {"gemma4"},
            "precision":format!("{:?}",self.precision), "attention_products":format!("{:?}",self.attention_dtype),
            "fused_weighted_norm":self.optimized(), "fused_rope":self.optimized(),
            "fused_value_norm":self.optimized(), "fused_gelu_mul":self.optimized(),
            "fused_layer_scale":self.optimized(), "text_padding_multiple":if self.optimized() {8} else {32},
            "chunk_kv_retention":if self.discard_unused_kv() {"continuation chunks only"} else {"original"},
            "attention_accumulation":"F32", "softmax":if metal {"F32 with dense masks on Metal"} else {"F32 with positional masks on CUDA"}, "query_tile_max":QUERY_TILE,
            "score_workspace_mib":self.ops.score_mib(), "long_attention":"unique GQA K/V", "prefill_chunk":self.ops.prefill_chunk(),
            "short_attention_batch":if self.optimized() {32} else {1}, "text_bucket_tokens":32,
            "text_batch_max":32, "text_batch_tokens_max":8192,
            "gemm":if metal {"Candle Metal"} else {"covered invariant table shapes share a GEMM; otherwise fixed per-prompt GEMMs"},
            "readout":"FP32 code rows, final logit softcap", "state_cache":false,
            "encoder_weights":if metal {"F32"} else {"BF16"}, "encoder_compute":format!("{:?}",self.encoder_dtype())});
        if let Some(path) = self.metal_readout {
            description["metal_path"] = json!(path.id());
            if path == MetalPath::MiniReadout {
                description["softmax"] = json!("F32 with positional masks on Mini tiles, dense masks on fallback");
                if self.precision == Precision::F16 {
                    description["gemm"] = json!("Candle Metal with Mini Steel projection tiles");
                    description["attention_products"] = json!("F16 on Mini tiles and last query, F32 on fallback");
                }
            }
        }
        if let Some(limits) = self.two_way {
            description["two_way"] = json!({"max_prompt":limits.max_prompt,"max_record":limits.max_record,
                "global_attention":"whole prompt excluding padding", "sliding_attention":"causal text",
                "padding_multiple":self.two_way_alignment(), "batch":if self.optimized() && !self.cfg.text_only {
                    Some(json!({"bucket_tokens":64,"max_tokens":2048,"max_prompt":512,"max_rows":32}))
                } else {None}});
        }
        if self.optimized() && self.two_way.is_some() && !self.cfg.text_only {
            description["gemm"] = json!("invariant table when covered, otherwise batched cuBLAS");
        }
        #[cfg(feature = "cuda")]
        if self.weights.get().layers.iter().any(|l| matches!(l.q, packed::Matrix::Fp8(_))) {
            description["gemma_fp8"] = json!("row");
            description["gemm"] = json!("native E4M3 MMA for dense row FP8 projections");
        }
        #[cfg(feature = "cuda")]
        if self.weights.get().layers.iter().any(|l| matches!(l.q, packed::Matrix::U1 { fused: Some(_), .. })) {
            description["u1_gemm"] = json!("fused");
        }
        if metal && self.chunk_long {
            description["u1_gemm"] = json!("dense");
        }
        if !self.weights.get().u1_host_mlp_layers.is_empty() {
            description["u1_host_mlp_layers"] = json!(self.weights.get().u1_host_mlp_layers);
        }
        if let Some(vl) = &self.weights.get().varloop {
            description["architecture"] = json!(if self.cfg.unified { "gemma4_unified_text" } else { "gemma4_text" });
            description["varloop"] = vl.describe();
            description["prefill_chunk"] = Value::Null;
            description["text_padding_multiple"] = json!(1);
            description["text_batch_max"] = json!(1);
            description["short_attention_batch"] = json!(1);
            description["text_bucket_tokens"] = Value::Null;
            description["text_batch_tokens_max"] = json!(self.cfg.max_positions);
            description["chunk_kv_retention"] = Value::Null;
            description["encoder_weights"] = Value::Null;
            description["encoder_compute"] = Value::Null;
        }
        if self.ops.is_omni() {
            description["causal_pv"] =
                json!("BF16 operands and FP32 accumulation for document tiles and global readout");
            description["attention_kernel"] = json!(crate::KernelSet::GemmaOmniV5.id());
        }
        if self.expert_fused() {
            description["attention_kernel"] = json!(basal_core::calibration::EXPERT_ATTENTION_KERNEL);
            description["softmax"] = json!("online FP32, BF16 weights before PV, FP32 readout attention");
            description["query_tile_max"] = json!(16);
            description["prefill_attention_operands"] = json!("BF16");
        }
        if self.chunk_long && self.readout == Readout::Bf16Rounded {
            description["readout_bf16_rounded"] = json!(true);
            description["readout"] = json!("FP32 code rows, final logit softcap, BF16 rounding");
        }
        if self.host_layers > 0 {
            description["gemma_host_layers"] = json!(self.host_layers);
        }
        if self.table_offload() {
            description["table_offload"] = json!(true);
        }
        if self.weights.get().w8a16 {
            description["quantization"] = json!("int8_w8a16");
            description["gemm"] = json!("W8A16 for aligned interior attention and MLP projections");
        }
        if !self.following.is_empty() {
            description["layer_split"] = json!({"stages": self.stages().map(|s| json!({"device":s.device,
                "layers":[s.range.start,s.range.end], "embedding":s.weights.get().embed.is_some(),
                "media_encoders":s.processor.is_some()})).collect::<Vec<_>>(),
                "transfer": crate::STAGE_TRANSFER, "execution":"sequential layers; independent gates per GPU"});
        }
        description
    }
    fn letter_logits(&mut self, rows: &[&Packed], letters: &[&[Vec<u32>]]) -> Result<Vec<Vec<Vec<f32>>>> {
        ensure!(!self.lineage.health.is_lost(), crate::LOST);
        let owners = self.owners();
        let mut gates = StageGates::new(&owners);
        let result = self.letter_logits_on(rows, letters, &mut gates);
        gates.end(result)
    }
    fn fork(&self) -> Result<Self> {
        Ok(Self {
            dev: self.dev.clone(),
            device: self.device,
            cfg: self.cfg.clone(),
            two_way: self.two_way,
            host_layers: self.host_layers,
            chunk_long: self.chunk_long,
            packed_experts: self.packed_experts,
            following: self.following.iter().map(Self::fork).collect::<Result<_>>()?,
            range: self.range.clone(),
            lineage: self.lineage.clone(),
            transfers: self.transfers.clone(),
            weights: self.weights.clone(),
            precision: self.precision,
            attention_dtype: self.attention_dtype,
            ops: self.ops,
            metal_readout: self.metal_readout,
            readout: self.readout,
            gate: None,
            stop: None,
            load_s: 0.0,
            processor: self.processor.clone(),
            media_slot: None,
        })
    }
    fn set_device_gate(&mut self, device: usize, gate: Arc<Gate>, urgent: bool) -> Result<()> {
        Ok(self.set_device_work_class(device, gate, WorkClass::from_urgent(urgent))?)
    }
    fn set_device_work_class(
        &mut self,
        device: usize,
        gate: Arc<Gate>,
        class: WorkClass,
    ) -> std::result::Result<(), ExecutionError> {
        if class == WorkClass::Background {
            if let BackgroundSupport::Unsupported(reason) = self.background_support(0) {
                return Err(ExecutionError::Unsupported { reason });
            }
        }
        let devices: Vec<usize> = self.stages().map(|s| s.device).collect();
        let stage = if device == self.device {
            self
        } else {
            self.following
                .iter_mut()
                .find(|s| s.device == device)
                .ok_or(ExecutionError::NoSuchDevice { device, devices })?
        };
        stage.gate = Some((gate, class));
        Ok(())
    }
    /// Drained gate releases and stop checks at every stage entry, decoder layer, encoder block and media item.
    /// Only invariant GEMM tables are accepted and uncovered shapes use fixed GEMMs, so background never tunes.
    fn background_support(&self, _max_forward_tokens: usize) -> BackgroundSupport {
        if self.two_way.is_some() || self.cfg.text_only {
            return BackgroundSupport::Unsupported("whole-prompt Gemma work has no background memory bound".into());
        }
        BackgroundSupport::Supported
    }
    /// Per stage, the largest of: a bucket of short prompts (at most 32 rows, 512 positions, 8192 tokens), the last
    /// 2048-token chunk of the longest prompt with its whole K/V cache, and per media plan its encoders (items in
    /// order, earlier outputs kept) and its prompts (chunks extended over a unified image span) with the media
    /// session held. Gemma has no evidence head.
    fn device_work_bound(&self, shape: &basal_core::planner::DeviceWorkShape) -> basal_core::planner::DeviceWorkBound {
        use basal_core::planner::{DeviceBytes, DeviceWorkBound, DeviceWorkEstimate, MediaItemShape};
        if self.two_way.is_some() || self.cfg.text_only {
            return DeviceWorkBound::Unknown(
                "Gemma two-way and recurrent whole-prompt allocations are not modelled".into(),
            );
        }
        let stages: Vec<&GemmaBackend> = self.stages().collect();
        let count = stages.len();
        let mut peaks = vec![crate::Tally::default(); count];
        let mut run = |w: StepWork, stage0: crate::Tally| {
            for (i, stage) in stages.iter().enumerate() {
                let mut t = stage.step_work(i == 0, i + 1 == count, w);
                if i == 0 {
                    t = t.plus(stage0);
                }
                peaks[i] = peaks[i].peak(t);
            }
        };
        let longest = shape.longest_prompt.max(1);
        let codes = shape.prompt_letters;
        if shape.short_prompts {
            let tokens = longest.min(512).div_ceil(32) * 32;
            let batch = (8192 / tokens).clamp(1, 32);
            run(
                StepWork { batch, tokens, past: 0, cache_next: false, media_tokens: 0, codes },
                crate::Tally::default(),
            );
        }
        if longest > 512 {
            let tokens = longest.min(self.ops.prefill_chunk() as u64);
            let past = longest - tokens;
            run(StepWork { batch: 1, tokens, past, cache_next: true, media_tokens: 0, codes }, crate::Tally::default());
        }
        let mut encode_peak = crate::Tally::default();
        if !shape.media.is_empty() {
            let Some(encoders) = self.weights.get().encoders.as_ref() else {
                return DeviceWorkBound::Unknown("media encoders are not loaded on this model".into());
            };
            let dt = self.encoder_dtype();
            let dims = crate::gemma_encoders::EncoderDims {
                d: Self::bytes(dt),
                ea: Self::bytes(self.attention_dtype),
                w: Self::bytes(encoders.weight_dtype()),
                widen: encoders.weight_dtype() != dt,
                cuda: cfg!(feature = "cuda") && self.dev.is_cuda(),
            };
            let h = self.cfg.hidden as u64;
            for m in &shape.media {
                // the media session: every encoded item (soft tokens x hidden in the encoder dtype)
                let mut slot = crate::Tally::default();
                for item in &m.items {
                    encode_peak = encode_peak.peak(slot.plus(encoders.work(item, &dims)));
                    slot.add(crate::prod(&[item.soft_tokens(), h, dims.d]));
                }
                let span = if self.cfg.unified {
                    m.items
                        .iter()
                        .filter(|x| matches!(x, MediaItemShape::Image { .. }))
                        .map(MediaItemShape::soft_tokens)
                        .max()
                        .unwrap_or(0)
                } else {
                    0
                };
                let prompt = m.longest_prompt.max(1);
                let tokens = prompt.min(self.ops.prefill_chunk() as u64 + span);
                let media_tokens = m.items.iter().map(MediaItemShape::soft_tokens).sum::<u64>().min(tokens);
                let step = StepWork { batch: 1, tokens, past: prompt - tokens, cache_next: true, media_tokens, codes };
                run(step, slot);
            }
        }
        peaks[0] = peaks[0].peak(encode_peak);
        let devices = stages
            .iter()
            .zip(&peaks)
            .map(|(s, t)| DeviceBytes { device: s.device, bytes: t.bytes, allocations: t.allocations })
            .collect();
        DeviceWorkBound::Estimate(DeviceWorkEstimate {
            devices,
            basis: format!(
                "Gemma {} {:?}, attention {:?}, optimized {}, {} stage(s); longest prompt {} tokens, short buckets {}, \
                 {} media plan(s); later rounds worst case: {}",
                if self.cfg.unified { "unified" } else { "towers" },
                self.precision,
                self.attention_dtype,
                self.optimized(),
                count,
                shape.longest_prompt,
                shape.short_prompts,
                shape.media.len(),
                shape.worst_case_rounds
            ),
        })
    }
    /// Background forks: Gemma keeps no state cache; the media slot is ended. Chunk K/V caches are per call.
    fn configure_background(&mut self) -> std::result::Result<(), ExecutionError> {
        if let BackgroundSupport::Unsupported(reason) = self.background_support(0) {
            return Err(ExecutionError::Unsupported { reason });
        }
        self.media_slot = None;
        Ok(())
    }
    /// A token is accepted only when every stage is gated as background work.
    fn set_stop_token(&mut self, stop: Option<StopToken>) -> std::result::Result<(), ExecutionError> {
        if stop.is_some() && !self.stages().all(|s| matches!(s.gate, Some((_, WorkClass::Background)))) {
            return Err(ExecutionError::InvalidState {
                reason: "background work needs the background gate of every GPU of the model".into(),
            });
        }
        self.stop = stop;
        Ok(())
    }
    fn media_processor(&self) -> Option<Arc<basal_core::media::Processor>> {
        self.processor.clone()
    }
    fn host_staging(&self) -> Option<basal_core::planner::HostStaging> {
        if self.two_way.is_some() || self.cfg.text_only {
            return None;
        }
        let head_dim = self.cfg.layers.iter().map(|l| l.head_dim).max().unwrap_or(0);
        // per token: ids, per-layer-input ids, media groups and the RoPE cos/sin tables of every distinct head size
        // (two f32 tables of head_dim per token each); per readout the code logits; media features are copied to
        // the device from the plan's buffers (one host staging copy counted)
        #[cfg(not(feature = "cuda"))]
        let mask = (QUERY_TILE * 4) as u64;
        #[cfg(feature = "cuda")]
        let mask = 0u64;
        let table = if self.table_offload() { offload::TILE_BYTES as u64 } else { 0 };
        Some(basal_core::planner::HostStaging {
            fixed: (1 << 20) + table,
            per_token: (2 * 2 * head_dim * 4 * 2 + 64) as u64 + mask,
            per_row: 1024,
            per_readout: 128,
            per_letter: 16,
            per_media_value: 4,
            per_evidence_token: 0,
        })
    }
    fn device_health(&self) -> Option<basal_core::DeviceHealth> {
        Some(self.lineage.health.clone())
    }
    fn set_gate(&mut self, gate: Arc<Gate>, urgent: bool) {
        let class = WorkClass::from_urgent(urgent);
        self.gate = Some((gate.clone(), class));
        for stage in &mut self.following {
            stage.gate = Some((gate.clone(), class));
        }
    }
}
