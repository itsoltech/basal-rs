//! Cortex U1 A16 v1. Gauge changes are already folded into the checkpoint, including
//! its ordinary BF16 weights. Apply Had.16.3 to weights or, for fused GEMM, to activations.

use std::fs::File;
use std::io::{BufReader, ErrorKind, Read};
use std::os::unix::fs::FileExt;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use basal_core::architecture::GemmaConfig;
use candle_core::{DType, Device, Tensor};
use safetensors::{tensor::Metadata, Dtype};
use serde::Deserialize;

#[cfg(feature = "cuda")]
mod cuda;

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
            Self::Fp8(_) | Self::U1 { .. } => None,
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
        }
    }
}

#[derive(Deserialize)]
struct Gauge {
    name: String,
    spec: String,
    u1_layers: Vec<usize>,
    #[serde(default)]
    physical_compact: bool,
    compact_format: Option<String>,
    #[serde(default)]
    u1_embed: bool,
    embed_scale: Option<f64>,
    #[serde(default)]
    rowfp8_layers: Vec<usize>,
}

pub(super) struct PackedWeights {
    gauge: Gauge,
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

    fn edge(dir: &Path, gauge: &Gauge) -> Result<Self> {
        // Pin the cache identifiers shipped with Cortex 1.0. These identify supported
        // packs without authenticating the bytes of a locally modified checkpoint.
        let fingerprint = match gauge.name.as_str() {
            "basal-cortex-1.0-edge" => "a80ac7b61bc14edf5290979d",
            "basal-cortex-1.0-expert-edge" => "c44055cd5ad25824dbb89600",
            "basal-cortex-1.0-ultra-edge" => "d5554e0b0fafbd893a554734",
            name => bail!("unsupported U1 Edge cache for {name}"),
        };
        let spec = if gauge.u1_layers == [1, 2, 3, 4, 6, 7, 8, 9, 10, 37, 38, 39, 40, 42, 43, 44, 45] {
            "outer17".to_owned()
        } else {
            gauge.u1_layers.iter().map(usize::to_string).collect::<Vec<_>>().join(",")
        };
        ensure!(spec == gauge.spec && !gauge.u1_embed, "inconsistent U1 Edge layer or embedding specification");
        let cache = Self::open(&dir.join(format!("u1_a16_cache_{spec}_emb0.safetensors")))?;
        let meta = cache.header.metadata().as_ref().context("missing U1 cache metadata")?;
        for (key, value) in
            [("packer_version", "v1"), ("spec", spec.as_str()), ("pack_emb", "0"), ("weight_fingerprint", fingerprint)]
        {
            ensure!(meta.get(key).map(String::as_str) == Some(value), "unexpected U1 cache {key} for {}", gauge.name);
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
        self.gauge.physical_compact
    }

    /// U1 reserves every decoder projection in the layer before dense FP8 selection.
    #[cfg(feature = "cuda")]
    pub(super) fn is_u1_layer(&self, layer: usize) -> bool {
        self.gauge.u1_layers.contains(&layer)
    }

    pub(super) fn open(dir: &Path, cfg: &GemmaConfig) -> Result<Option<Self>> {
        let path = dir.join("u1a16_gauge_meta.json");
        let file = match File::open(&path) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            result => result.with_context(|| format!("opening {}", path.display()))?,
        };
        ensure!(file.metadata()?.len() <= 1 << 20, "U1 gauge metadata exceeds 1 MiB");
        let gauge: Gauge = serde_json::from_reader(BufReader::new(file)).context("invalid u1a16_gauge_meta.json")?;
        ensure!(
            !gauge.u1_layers.is_empty()
                && gauge.u1_layers.windows(2).all(|p| p[0] < p[1])
                && gauge.u1_layers.iter().all(|&i| i < cfg.layers.len()),
            "expected unique, increasing U1 layers within Gemma's layer range"
        );
        ensure!(gauge.rowfp8_layers.is_empty(), "U1 with RowFP8 layers is unsupported");
        let shards = if gauge.physical_compact {
            ensure!(gauge.compact_format.as_deref() == Some("basal_u1a16_compact_v1"), "unsupported U1 compact format");
            ensure!(
                gauge.embed_scale.is_none_or(|scale| scale as f32 == (cfg.hidden as f64).sqrt() as f32),
                "U1 embedding scale differs from Gemma's sqrt(hidden)"
            );
            basal_core::checkpoint::files(dir)?.iter().map(|p| Shard::open(p)).collect::<Result<_>>()?
        } else {
            ensure!(gauge.compact_format.is_none(), "compact_format requires physical_compact");
            vec![Shard::edge(dir, &gauge)?]
        };
        Ok(Some(Self {
            #[cfg(feature = "cuda")]
            fused: match std::env::var_os("BASAL_U1_GEMM") {
                None => None,
                Some(mode) if mode == "fused" => {
                    Some(if gauge.physical_compact { cuda::Fused::Compact } else { cuda::Fused::Edge })
                }
                Some(_) => bail!("BASAL_U1_GEMM accepts only 'fused' or must be unset"),
            },
            gauge,
            shards,
        }))
    }

    fn keys(&self, name: &str) -> Option<(String, String, Part)> {
        let module = name.strip_suffix(".weight")?;
        if module == "model.embed_tokens" && self.gauge.u1_embed {
            // The input path applies sqrt(hidden). The tied code head needs these rows unscaled.
            return Some((format!("{module}.qweight"), format!("{module}.scales"), Part::Whole));
        }
        let (layer, projection) = module.strip_prefix("model.layers.")?.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        if !self.gauge.u1_layers.contains(&layer) {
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
        if self.gauge.physical_compact {
            Some((format!("{module}.qweight"), format!("{module}.scales"), Part::Whole))
        } else {
            Some((format!("L{layer}.{key}.q"), format!("L{layer}.{key}.s"), part))
        }
    }

    fn section(&self, key: &str, dtype: Dtype, shape: [usize; 2]) -> Result<(&File, u64)> {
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

    pub(super) fn load(&self, name: &str, shape: &[usize], dtype: DType, dev: &Device) -> Result<Option<Tensor>> {
        self.projection(name, shape, dtype, dev)?.map(|matrix| matrix.materialize()).transpose()
    }

    pub(super) fn projection(&self, name: &str, shape: &[usize], dtype: DType, dev: &Device) -> Result<Option<Matrix>> {
        #[cfg(feature = "cuda")]
        ensure!(self.fused.is_none() || dtype == DType::BF16, "BASAL_U1_GEMM=fused requires BF16 compute precision");
        let Some((q, scales, part)) = self.keys(name) else {
            return Ok(None);
        };
        let &[rows, cols] = shape else { bail!("U1 tensor {name} must be a matrix") };
        ensure!(rows > 0 && cols > 0 && cols.is_multiple_of(32), "invalid U1 tensor {name} shape {shape:?}");
        let len = rows.checked_mul(cols).context("U1 element count overflow")?;
        ensure!(len <= u32::MAX as usize, "U1 tensor {name} exceeds device indexing range");
        // Edge stacks gate then up along the output dimension. Read only the requested half.
        let (packed_rows, first) = match part {
            Part::Whole => (rows, 0),
            Part::Gate => (rows * 2, 0),
            Part::Up => (rows * 2, len),
        };
        let (q_file, q_start) = self.section(&q, Dtype::U8, [packed_rows, cols / 2])?;
        let (s_file, s_start) = self.section(&scales, Dtype::F16, [packed_rows, cols / 32])?;

        let source =
            Source { q_file, q_start: q_start + first as u64 / 2, s_file, s_start: s_start + first as u64 / 16, len };
        #[cfg(feature = "cuda")]
        if let (Device::Cuda(device), DType::BF16 | DType::F16 | DType::F32) = (dev, dtype) {
            let weights = cuda::Packed::upload(&source, dtype, device).with_context(|| format!("loading {name}"))?;
            return Ok(Some(Matrix::U1 { shape: (rows, cols), weights: Box::new(weights), fused: self.fused }));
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
            // Positive finite FP16, including subnormals. Reject bad scales before either decoder uses them.
            ensure!(
                scales.chunks_exact(2).all(|s| (1..0x7c00).contains(&u16::from_le_bytes([s[0], s[1]]))),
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
