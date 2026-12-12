//! Cortex row-scaled E4M3 projections. Quantize one BF16 weight at load time and one
//! BF16 activation per projection group. The native MMA kernel applies both FP32 scales before its BF16 store.

use std::ops::Range;

use anyhow::{bail, ensure, Context, Result};
use basal_core::architecture::GemmaConfig;
use candle_core::cuda_backend::{
    cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg},
    CudaDevice, DeviceId, WrapErr,
};
use candle_core::{op::BackpropOp, CudaStorage, DType, Device, Storage, Tensor, TensorId};
use half::bf16;

use crate::{fused::cu, Precision};

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/gemma_fp8.ptx"));
const TILE: u32 = 64;
const MAX_ROW: usize = 65_536; // varloop_kernels.check_row
const KEEP: usize = 2;

/// Upstream VarLoopGemma4Graph._quant_rowfp8 keeps two layers at each end.
/// The U1 loader takes precedence over this range, including at the boundaries.
pub(super) fn layers(
    cfg: &GemmaConfig,
    dev: &Device,
    two_way: bool,
    precision: Precision,
    host_layers: usize,
    packed: Option<&super::packed::PackedWeights>,
) -> Result<Range<usize>> {
    let Some(value) = std::env::var_os("BASAL_GEMMA_FP8").filter(|s| !s.is_empty()) else {
        return Ok(0..0);
    };
    ensure!(value == "row", "BASAL_GEMMA_FP8 must be row or unset");
    ensure!(
        packed.is_none_or(|p| !p.physical_compact()),
        "BASAL_GEMMA_FP8=row is incompatible with a physical_compact U1 checkpoint"
    );
    ensure!(cfg.text_only && two_way, "row FP8 requires a two-way Cortex VarLoop checkpoint");
    ensure!(cfg.moe.is_none(), "row FP8 does not support Cortex MoE experts");
    ensure!(precision == Precision::Bf16, "row FP8 requires BF16 precision");
    ensure!(host_layers == 0, "row FP8 does not support Gemma host layers");
    let (major, minor) = dev.as_cuda_device()?.cuda_stream().context().compute_capability().w()?;
    ensure!((major, minor) >= (8, 9), "row FP8 needs CUDA sm89 or newer, found {major}.{minor}");
    let range = KEEP..cfg.layers.len().saturating_sub(KEEP);
    ensure!(
        range.clone().any(|i| packed.is_none_or(|p| !p.is_u1_layer(i))),
        "row FP8 has no dense projections outside U1 and BF16 boundary layers"
    );
    Ok(range)
}

fn kernel(dev: &CudaDevice, name: &str) -> candle_core::Result<cu::Kernel> {
    cu::func(dev, name, "basal_gemma_fp8", |_| Ok(PTX))
}

/// Each u16 holds adjacent E4M3 codes, low byte first. Scales are one FP32 per row.
struct Rows {
    codes: CudaSlice<u16>,
    scales: CudaSlice<f32>,
}

#[derive(Default)]
pub(super) struct Activation(Option<(TensorId, Rows)>);

fn quantize(input: &Tensor, rows: usize, k: usize) -> Result<Rows> {
    let count = rows.checked_mul(k).context("row FP8 input size overflow")?;
    ensure!(
        (1..=i32::MAX as usize).contains(&rows)
            && (1..=MAX_ROW).contains(&k)
            && k.is_multiple_of(16)
            && count.checked_mul(2).is_some()
            && count == input.elem_count(),
        "invalid row FP8 input [{rows}, {k}], expected a multiple of 16 up to {MAX_ROW} columns"
    );
    let input = input.contiguous()?;
    let (storage, layout) = input.storage_and_layout();
    let Storage::Cuda(src) = &*storage else { bail!("row FP8 requires CUDA") };
    let start = layout.start_offset();
    ensure!(start.is_multiple_of(2), "unaligned BF16 input for row FP8");
    let end = start.checked_add(count).context("row FP8 input range overflow")?;
    let data = src.as_cuda_slice::<bf16>()?.try_slice(start..end).context("row FP8 input exceeds CUDA storage")?;
    let dev = &src.device;
    let kernel = kernel(dev, "gemma_fp8_quantize")?;
    // SAFETY: the checked dimensions fit both owned allocations. The same-stream launch below
    // initializes every code and scale before either buffer can be consumed.
    let (mut codes, mut scales) = unsafe { (dev.alloc::<u16>(count / 2)?, dev.alloc::<f32>(rows)?) };
    let mut args = kernel.builder();
    let k = k as u32;
    args.arg(&data).arg(&mut codes).arg(&mut scales).arg(&k);
    let config = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: one block per contiguous row, with the eight warps expected by the reduction.
    // The aligned input holds rows*k BF16 values. Each pair and each scale has one writer.
    // All buffers live through enqueue and their use and release are ordered on this device's stream.
    unsafe { args.launch(config) }.w()?;
    Ok(Rows { codes, scales })
}

/// Immutable after load. The backend shares only these weights across its lanes.
pub(super) struct Weight {
    data: Rows,
    width: usize,
    device: DeviceId,
}

impl Weight {
    pub(super) fn new(weight: &Tensor) -> Result<Self> {
        let (n, k) = weight.dims2()?;
        ensure!(n.is_multiple_of(16), "row FP8 requires an output width divisible by 16, got {n}");
        let device = weight.device().as_cuda_device()?.id();
        Ok(Self { data: quantize(weight, n, k)?, width: k, device })
    }

    pub(super) fn dims2(&self) -> (usize, usize) {
        (self.data.scales.len(), self.width)
    }

    pub(super) fn project(&self, x: &Tensor, shared: Option<&mut Activation>) -> Result<Tensor> {
        let (batch, tokens, k) = x.dims3()?;
        let (n, width) = self.dims2();
        let dev = x.device().as_cuda_device()?;
        ensure!(dev.id() == self.device && k == width && x.dtype() == DType::BF16, "incompatible row FP8 input");
        let m = batch.checked_mul(tokens).context("row FP8 row count overflow")?;
        if m == 0 {
            return Ok(Tensor::zeros((batch, tokens, n), DType::BF16, x.device())?);
        }
        let count = m.checked_mul(n).context("row FP8 output size overflow")?;
        ensure!(count.checked_mul(2).is_some(), "row FP8 output byte count overflow");
        let grid = (u32::try_from(n)?.div_ceil(TILE), u32::try_from(m)?.div_ceil(TILE), 1);
        ensure!(grid.1 <= 65_535, "row FP8 input exceeds CUDA grid height");
        let mut local = Activation::default();
        let (source, input) = match &mut shared.unwrap_or(&mut local).0 {
            Some(cached) => cached,
            empty @ None => empty.insert((x.id(), quantize(x, m, k)?)),
        };
        ensure!(*source == x.id(), "row FP8 projections require the same shared input");
        let kernel = kernel(dev, "gemma_fp8_mm")?;
        // SAFETY: this fresh output holds the entire BF16 result and is exposed only
        // after successful enqueue of the kernel writing it on the owning stream.
        let mut output = unsafe { dev.alloc::<bf16>(count)? };
        let mut args = kernel.builder();
        let dims = (m as u32, n as u32, k as u32);
        args.arg(&input.codes).arg(&input.scales).arg(&self.data.codes).arg(&self.data.scales);
        args.arg(&mut output).arg(&dims.0).arg(&dims.1).arg(&dims.2);
        let config = LaunchConfig { grid_dim: grid, block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: the tensor ID binds cached rows to this immutable input, and both operands
        // come from quantize on this Candle device. Row strides are multiples
        // of 16 bytes, and N is even for paired BF16 stores. Each four-warp tile writes one disjoint
        // portion of [M,N], with bounds checks on all tails. The stage publishes immutable weights
        // after synchronization. Temporaries live through enqueue and are freed in stream order.
        unsafe { args.launch(config) }.w()?;
        let storage = CudaStorage::wrap_cuda_slice(output, dev.clone());
        Ok(Tensor::from_storage(Storage::Cuda(storage), (batch, tokens, n), BackpropOp::none(), false))
    }
}
