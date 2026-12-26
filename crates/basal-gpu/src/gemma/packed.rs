//! Cortex U1 A16 v1. Gauge changes are already folded into the checkpoint, including
//! its ordinary BF16 weights. Apply Had.16.3 to weights or, for fused GEMM, to activations.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use basal_core::architecture::GemmaConfig;
use basal_core::manifest::U1Gauge;
use candle_core::{DType, Device, Tensor};
use safetensors::{tensor::Metadata, Dtype};

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub(super) use cuda::rotate;

/// Scratch for one immutable input on the current lane. Only the active format allocates a buffer.
#[derive(Default)]
pub(super) struct SharedInput {
    #[cfg(feature = "cuda")]
    fp8: super::fp8::Activation,
    #[cfg(feature = "cuda")]
    u1: cuda::Activation,
}

/// A CUDA U1 projection keeps only the packed checkpoint data between calls.
pub(super) enum Matrix {
    Dense(Tensor),
    #[cfg(feature = "cuda")]
    Fp8(Box<super::fp8::Weight>),
    #[cfg(feature = "cuda")]
    W8A16(Box<super::w8a16::Weight>),
    #[cfg(feature = "cuda")]
    U1 {
        shape: (usize, usize),
        weights: Box<cuda::Packed>,
        fused: Option<cuda::Fused>,
    },
}

impl Matrix {
    pub(super) fn dense(weight: Tensor) -> Self {
        Self::Dense(weight)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn gemm_table_shape(&self) -> Option<(usize, usize)> {
        match self {
            Self::Dense(weight) => weight.dims2().ok(),
            Self::U1 { shape, fused: None, .. } => Some(*shape),
            Self::Fp8(_) | Self::W8A16(_) | Self::U1 { .. } => None,
        }
    }

    pub(super) fn quantized_gemm(&self, x: &Tensor, shared: Option<&mut SharedInput>) -> Result<Option<Tensor>> {
        #[cfg(feature = "cuda")]
        if let Self::U1 { shape, weights, fused: Some(mode) } = self {
            return weights.gemm(*shape, x, *mode, shared.map(|s| &mut s.u1)).map(Some);
        }
        #[cfg(feature = "cuda")]
        if let Self::Fp8(weight) = self {
            return weight.project(x, shared.map(|s| &mut s.fp8)).map(Some);
        }
        #[cfg(feature = "cuda")]
        if let Self::W8A16(weight) = self {
            return weight.project(x).map(Some);
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (x, shared);
        Ok(None)
    }

    /// Keep the returned tensor only for the duration of one projection.
    pub(super) fn materialize(&self) -> Result<Tensor> {
        match self {
            Self::Dense(weight) => Ok(weight.clone()),
            #[cfg(feature = "cuda")]
            Self::U1 { shape, weights, .. } => weights.unpack(*shape),
            #[cfg(feature = "cuda")]
            Self::Fp8(_) => bail!("row FP8 weights require native FP8 projection"),
            #[cfg(feature = "cuda")]
            Self::W8A16(_) => bail!("int8 weights require native W8A16 projection"),
        }
    }
}

/// The input and the tied code head share unscaled rows. Gemma scales only the input.
pub(super) enum Embedding {
    Dense(Tensor),
    Offloaded(super::offload::Table),
    #[cfg(feature = "cuda")]
    U1 {
        codes: Tensor,
        scales: Tensor,
    },
}

/// Share one device index tensor between token and PLE lookups. File-backed
/// tables need only the host IDs, and media replacements use a fresh set.
pub(super) struct Indices<'a> {
    host: &'a [u32],
    tensor: Option<Tensor>,
}

impl<'a> Indices<'a> {
    pub(super) fn new(host: &'a [u32]) -> Self {
        Self { host, tensor: None }
    }

    fn on(&mut self, device: &Device) -> Result<&Tensor> {
        if self.tensor.as_ref().is_none_or(|ids| !ids.device().same_device(device)) {
            self.tensor = Some(Tensor::from_slice(self.host, self.host.len(), device)?);
        }
        self.tensor.as_ref().context("missing Gemma indices")
    }
}

impl Embedding {
    pub(super) fn rows(&self, ids: &mut Indices<'_>, dev: &Device) -> Result<Tensor> {
        match self {
            Self::Dense(weight) => Ok(weight.index_select(ids.on(weight.device())?, 0)?.to_device(dev)?),
            Self::Offloaded(table) => table.rows(ids.host, dev),
            #[cfg(feature = "cuda")]
            Self::U1 { codes, scales } => cuda::embedding_rows(codes, scales, ids.on(dev)?),
        }
    }
}

pub(super) struct PackedWeights {
    gauge: U1Gauge,
    shards: Vec<Shard>,
    #[cfg(feature = "cuda")]
    fused: Option<cuda::Fused>,
}

struct Shard {
    file: File,
    base: u64,
    header: Metadata,
}

impl Shard {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let size = file.metadata()?.len();
        let mut bytes = [0; 8];
        file.read_exact(&mut bytes)?;
        let len = u64::from_le_bytes(bytes);
        ensure!(len <= 100_000_000 && len <= size.saturating_sub(8), "invalid U1 safetensors header length");
        let mut bytes = vec![0; usize::try_from(len)?];
        file.read_exact(&mut bytes)?;
        // Metadata deserialization checks that shapes, dtypes and byte ranges agree.
        let header: Metadata = serde_json::from_slice(&bytes).context("U1 safetensors header")?;
        let base = len + 8;
        ensure!(header.data_len() as u64 == size - base, "U1 safetensors data length mismatch");
        Ok(Self { file, base, header })
    }

    fn edge(dir: &Path, gauge: &U1Gauge) -> Result<Self> {
        // Pin the cache identifiers shipped with Cortex 1.0. These identify supported
        // packs without authenticating the bytes of a locally modified checkpoint.
        let fingerprint = match gauge.name() {
            "basal-cortex-1.0-edge" => "a80ac7b61bc14edf5290979d",
            "basal-cortex-1.0-expert-edge" => "c44055cd5ad25824dbb89600",
            "basal-cortex-1.0-ultra-edge" => "d5554e0b0fafbd893a554734",
            name => bail!("unsupported U1 Edge cache for {name}"),
        };
        // U1Gauge validates this path component against the canonical list of layers.
        let spec = gauge.spec();
        let cache = Self::open(&dir.join(format!("u1_a16_cache_{spec}_emb0.safetensors")))?;
        let meta = cache.header.metadata().as_ref().context("missing U1 cache metadata")?;
        for (key, value) in
            [("packer_version", "v1"), ("spec", spec), ("pack_emb", "0"), ("weight_fingerprint", fingerprint)]
        {
            ensure!(meta.get(key).map(String::as_str) == Some(value), "unexpected U1 cache {key} for {}", gauge.name());
        }
        Ok(cache)
    }
}

enum Part {
    Whole,
    Gate,
    Up,
}

impl PackedWeights {
    #[cfg(feature = "cuda")]
    pub(super) fn physical_compact(&self) -> bool {
        self.gauge.physical_compact()
    }

    pub(super) fn packed_experts(&self) -> bool {
        self.gauge.packed_experts()
    }

    pub(super) fn chunk_long(&self) -> bool {
        self.gauge.chunk_long()
    }

    /// U1 covers every decoder projection in this layer, including host-resident MLPs.
    pub(super) fn is_u1_layer(&self, layer: usize) -> bool {
        self.gauge.u1_layers().contains(&layer)
    }

    pub(super) fn open(dir: &Path, cfg: &GemmaConfig) -> Result<Option<Self>> {
        let Some(gauge) = U1Gauge::load(dir, cfg)? else { return Ok(None) };
        let shards = if gauge.physical_compact() {
            Self::open_compact(dir, cfg, &gauge)?
        } else {
            vec![Shard::edge(dir, &gauge)?]
        };
        Ok(Some(Self {
            #[cfg(feature = "cuda")]
            fused: match std::env::var_os("BASAL_U1_GEMM") {
                None => gauge.chunk_long().then_some(cuda::Fused::Compact),
                Some(mode) if mode == "fused" => {
                    Some(if gauge.physical_compact() { cuda::Fused::Compact } else { cuda::Fused::Edge })
                }
                Some(_) => bail!("BASAL_U1_GEMM accepts only 'fused' or must be unset"),
            },
            gauge,
            shards,
        }))
    }

    /// Validate shard assignments and the packed layout before uploading any weights.
    /// Each read also checks dtype and shape.
    fn open_compact(dir: &Path, cfg: &GemmaConfig, gauge: &U1Gauge) -> Result<Vec<Shard>> {
        let mut expected = BTreeSet::new();
        let mut require = |module: &str| {
            expected.insert(format!("{module}.qweight"));
            expected.insert(format!("{module}.scales"));
        };
        if gauge.u1_embed() {
            require("model.embed_tokens");
        }
        for &i in gauge.u1_layers() {
            let layer = &cfg.layers[i];
            for name in ["self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
                require(&format!("model.layers.{i}.{name}"));
            }
            if !layer.shared_kv {
                require(&format!("model.layers.{i}.self_attn.k_proj"));
                if !layer.key_equals_value {
                    require(&format!("model.layers.{i}.self_attn.v_proj"));
                }
            }
        }
        if gauge.packed_experts() {
            for i in 0..cfg.layers.len() {
                require(&format!("model.layers.{i}.experts.gate_up_proj"));
                require(&format!("model.layers.{i}.experts.down_proj"));
            }
        }
        let mut shards = Vec::new();
        for (path, indexed) in basal_core::checkpoint::shards(dir)? {
            let shard = Shard::open(&path)?;
            let keys = shard.header.offset_keys();
            if !indexed.is_empty() {
                for key in &indexed {
                    ensure!(
                        !key.is_empty() && shard.header.info(key).is_some(),
                        "invalid weight_map entry {key:?} for {}",
                        path.display()
                    );
                }
                // Both loaders read by name across all shards, so no tensor may bypass the index.
                ensure!(keys.len() == indexed.len(), "unindexed tensor in {}", path.display());
            }
            for key in keys {
                ensure!(!key.ends_with(".bias"), "unsupported Compact bias {key}");
                if key.ends_with(".qweight")
                    || key.ends_with(".scales")
                    || key.ends_with(".row_scale")
                    || key.contains(".experts.")
                {
                    ensure!(expected.remove(&key), "unexpected or duplicate U1 tensor {key}");
                } else {
                    ensure!(
                        Self::keys(gauge, &key).is_none() && !(gauge.u1_embed() && key == "lm_head.weight"),
                        "unexpected dense copy of U1 tensor {key}"
                    );
                }
            }
            shards.push(shard);
        }
        if let Some(key) = expected.first() {
            bail!("missing U1 tensor {key}");
        }
        Ok(shards)
    }

    fn keys(gauge: &U1Gauge, name: &str) -> Option<(String, String, Part)> {
        let module = name.strip_suffix(".weight")?;
        if module == "model.embed_tokens" && gauge.u1_embed() {
            return Some((format!("{module}.qweight"), format!("{module}.scales"), Part::Whole));
        }
        let (layer, projection) = module.strip_prefix("model.layers.")?.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        if !gauge.u1_layers().contains(&layer) {
            return None;
        }
        let (key, part) = match projection {
            "self_attn.q_proj" => ("q_proj", Part::Whole),
            "self_attn.k_proj" => ("k_proj", Part::Whole),
            "self_attn.v_proj" => ("v_proj", Part::Whole),
            "self_attn.o_proj" => ("o_proj", Part::Whole),
            "mlp.down_proj" => ("down_proj", Part::Whole),
            "mlp.gate_proj" => ("gu", Part::Gate),
            "mlp.up_proj" => ("gu", Part::Up),
            _ => return None,
        };
        if gauge.physical_compact() {
            Some((format!("{module}.qweight"), format!("{module}.scales"), part))
        } else {
            Some((format!("L{layer}.{key}.q"), format!("L{layer}.{key}.s"), part))
        }
    }

    fn section<const N: usize>(&self, key: &str, dtype: Dtype, shape: [usize; N]) -> Result<(&File, u64)> {
        let mut found = self.shards.iter().filter_map(|s| s.header.info(key).map(|t| (s, t)));
        let (shard, tensor) = found.next().with_context(|| format!("missing U1 tensor {key}"))?;
        ensure!(found.next().is_none(), "duplicate U1 tensor {key}");
        ensure!(
            tensor.dtype == dtype && tensor.shape == shape,
            "U1 tensor {key}: expected {dtype:?} {shape:?}, got {:?} {:?}",
            tensor.dtype,
            tensor.shape
        );
        Ok((&shard.file, shard.base + tensor.data_offsets.0 as u64))
    }

    pub(super) fn load(&self, name: &str, shape: &[usize], dtype: DType, dev: &Device) -> Result<Option<Embedding>> {
        ensure!(
            !self.chunk_long() || dev.is_cuda() || dev.is_metal(),
            "packed Compact embedding requires CUDA or Metal"
        );
        let Some(matrix) = self.projection(name, shape, dtype, dev)? else { return Ok(None) };
        #[cfg(feature = "cuda")]
        if self.chunk_long() && dev.is_cuda() {
            let Matrix::U1 { shape: (rows, cols), weights, .. } = matrix else {
                bail!("expected a packed Compact embedding");
            };
            let (codes, scales) = weights.into_tensors();
            return Ok(Some(Embedding::U1 {
                codes: codes.reshape((rows, cols / 2))?,
                scales: scales.reshape((rows, cols / 32))?,
            }));
        }
        Ok(Some(Embedding::Dense(matrix.materialize()?)))
    }

    /// Both expert stacks are packed even in layers whose shared projections stay in BF16.
    fn expert_source(&self, layer: usize, projection: &str, shape: [usize; 3]) -> Result<Source<'_>> {
        ensure!(self.packed_experts(), "U1 checkpoint has no packed experts");
        ensure!(matches!(projection, "gate_up_proj" | "down_proj"), "unknown U1 expert projection {projection}");
        let [e, n, k] = shape;
        let len = e.checked_mul(n).and_then(|v| v.checked_mul(k)).context("U1 expert element count overflow")?;
        ensure!(
            len > 0 && len <= u32::MAX as usize && n.is_multiple_of(64) && k.is_multiple_of(64),
            "invalid U1 expert stack {shape:?}"
        );
        let name = format!("model.layers.{layer}.experts.{projection}");
        let (q_file, q_start) = self.section(&format!("{name}.qweight"), Dtype::U8, [e, n, k / 2])?;
        let (s_file, s_start) = self.section(&format!("{name}.scales"), Dtype::F16, [e, n, k / 32])?;
        Ok(Source { q_file, q_start, s_file, s_start, len, signed_scales: true })
    }

    pub(super) fn metal_expert_stack(
        &self,
        layer: usize,
        projection: &str,
        shape: [usize; 3],
        device: &Device,
    ) -> Result<Tensor> {
        // The last dimension and the decoder tile both contain whole groups of 32.
        // Decode the contiguous stack in file order, preserving the expert axis.
        self.expert_source(layer, projection, shape)?
            .dense(&shape, DType::BF16, device)
            .with_context(|| format!("loading model.layers.{layer}.experts.{projection}"))
    }

    #[cfg(feature = "cuda")]
    pub(super) fn expert_stack(
        &self,
        layer: usize,
        projection: &str,
        shape: [usize; 3],
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let device = device.as_cuda_device()?;
        let source = self.expert_source(layer, projection, shape)?;
        let [e, n, k] = shape;
        let (codes, scales) = cuda::Packed::upload(&source, DType::BF16, device)
            .with_context(|| format!("loading model.layers.{layer}.experts.{projection}"))?
            .into_tensors();
        Ok((codes.reshape((e, n, k / 2))?, scales.reshape((e, n, k / 32))?))
    }

    pub(super) fn projection(&self, name: &str, shape: &[usize], dtype: DType, dev: &Device) -> Result<Option<Matrix>> {
        #[cfg(feature = "cuda")]
        ensure!(self.fused.is_none() || dtype == DType::BF16, "fused U1 GEMM requires BF16 compute precision");
        let Some((q, scales, part)) = Self::keys(&self.gauge, name) else {
            return Ok(None);
        };
        let &[rows, cols] = shape else { bail!("U1 tensor {name} must be a matrix") };
        ensure!(rows > 0 && cols > 0 && cols.is_multiple_of(32), "invalid U1 tensor {name} shape {shape:?}");
        let len = rows.checked_mul(cols).context("U1 element count overflow")?;
        ensure!(len <= u32::MAX as usize, "U1 tensor {name} exceeds device indexing range");
        // Only the Edge cache stores gate then up in one tensor.
        let (packed_rows, first) = match (self.gauge.physical_compact(), &part) {
            (false, Part::Gate) => (rows * 2, 0),
            (false, Part::Up) => (rows * 2, len),
            _ => (rows, 0),
        };
        let (q_file, q_start) = self.section(&q, Dtype::U8, [packed_rows, cols / 2])?;
        let (s_file, s_start) = self.section(&scales, Dtype::F16, [packed_rows, cols / 32])?;

        let source = Source {
            q_file,
            q_start: q_start + first as u64 / 2,
            s_file,
            s_start: s_start + first as u64 / 16,
            len,
            signed_scales: self.chunk_long(),
        };
        #[cfg(feature = "cuda")]
        if let (Device::Cuda(device), DType::BF16 | DType::F16 | DType::F32) = (dev, dtype) {
            let weights = cuda::Packed::upload(&source, dtype, device).with_context(|| format!("loading {name}"))?;
            let fused = match part {
                Part::Gate | Part::Up if self.chunk_long() => Some(cuda::Fused::CompactGateUp),
                _ => self.fused,
            };
            return Ok(Some(Matrix::U1 { shape: (rows, cols), weights: Box::new(weights), fused }));
        }
        let weight = source.dense(shape, dtype, dev).with_context(|| format!("loading {name}"))?;
        Ok(Some(Matrix::dense(weight)))
    }
}

// Keep host scratch bounded even for the tied 262144 x 5376 embedding.
const TILE: usize = 1 << 22;

struct Source<'a> {
    q_file: &'a File,
    q_start: u64,
    s_file: &'a File,
    s_start: u64,
    len: usize,
    signed_scales: bool,
}

impl Source<'_> {
    fn dense(&self, shape: &[usize], dtype: DType, dev: &Device) -> Result<Tensor> {
        let mut decoded = vec![0f32; self.len.min(TILE)];
        let dst = Tensor::zeros(self.len, dtype, dev)?;
        self.read_tiles(|offset, codes, scales| {
            let decoded = &mut decoded[..codes.len() * 2];
            decode(codes, scales, decoded);
            let tile = Tensor::from_slice(decoded, decoded.len(), dev)?;
            // Finish the upload before reusing the host buffer.
            dev.synchronize()?;
            dst.slice_set(&tile.to_dtype(dtype)?, 0, offset)?;
            Ok(())
        })?;
        Ok(dst.reshape(shape)?)
    }

    fn read_tiles(&self, mut write: impl FnMut(usize, &[u8], &[u8]) -> Result<()>) -> Result<()> {
        let mut codes = vec![0; self.len.min(TILE) / 2];
        let mut scales = vec![0; self.len.min(TILE) / 16];
        for offset in (0..self.len).step_by(TILE) {
            let count = TILE.min(self.len - offset);
            let codes = &mut codes[..count / 2];
            let scales = &mut scales[..count / 16];
            self.q_file.read_exact_at(codes, self.q_start + offset as u64 / 2).context("reading U1 codes")?;
            self.s_file.read_exact_at(scales, self.s_start + offset as u64 / 16).context("reading U1 scales")?;
            // Max and Expert Compact fold signs into their MSE scales. Validate
            // the magnitude without changing the signed FP16 bytes used by CUDA.
            let mask = if self.signed_scales { 0x7fff } else { 0xffff };
            ensure!(
                scales.chunks_exact(2).all(|s| (1..0x7c00).contains(&(u16::from_le_bytes([s[0], s[1]]) & mask))),
                "invalid U1 group scale"
            );
            write(offset, codes, scales)?;
        }
        Ok(())
    }
}

// Rows of upstream's _HAD16_EXACT in basal/u1_a16_{triton,compact}.py.
// The matrix is not symmetric. Each successive nibble contributes a row to z @ R.
const HAD16: [&[u8; 16]; 16] = [
    b"++++++++++++++++",
    b"+-+-+-+-+-+-+-+-",
    b"++--++--++--++--",
    b"+--++--++--++--+",
    b"++++----++++----",
    b"+-+--+-++-+--+-+",
    b"++----++++----++",
    b"+--+-++-+--+-++-",
    b"++++++++--------",
    b"+++-+------+-+++",
    b"++-+---+--+-+++-",
    b"++---++---+++--+",
    b"+-++-+---+--+-++",
    b"+-+---++-+-+++--",
    b"+--++-+--++--+-+",
    b"+---++-+-+++--+-",
];

fn decode(codes: &[u8], scales: &[u8], dst: &mut [f32]) {
    for ((bytes, scale), group) in codes.chunks_exact(16).zip(scales.chunks_exact(2)).zip(dst.chunks_exact_mut(32)) {
        let scale = half::f16::from_le_bytes([scale[0], scale[1]]).to_f32();
        // Both 16-element vectors share one FP16 scale. Signed sums fit in [-128,128],
        // so scaling once after the exact integer transform is exact in FP32.
        let mut sums = [0i16; 32];
        for (&byte, row) in bytes.iter().zip(HAD16) {
            let lo = i16::from(byte & 15) - 8;
            let hi = i16::from(byte >> 4) - 8;
            for j in 0..16 {
                let sign = if row[j] == b'+' { 1 } else { -1 };
                sums[j] += lo * sign;
                sums[j + 16] += hi * sign;
            }
        }
        for (out, sum) in group.iter_mut().zip(sums) {
            *out = f32::from(sum) * (scale * 0.25);
        }
    }
}
