//! Device-resident U1 groups. Fused GEMM needs only a rotated activation buffer.

use anyhow::{bail, ensure, Context, Result};
use candle_core::backend::BackendDevice;
use candle_core::cuda_backend::{
    cudarc::driver::{CudaSlice, CudaView, LaunchConfig, PushKernelArg},
    CudaDevice, CudaStorageSlice, WrapErr,
};
use candle_core::{op::BackpropOp, CudaStorage, DType, Shape, Storage, Tensor, TensorId};

use super::{Source, HAD16};
use crate::fused::cu;

// U1Signs in kernels.cu. Each signed DP4A word holds four successive rows
// of the same column, in the byte order of the packed codes.
const SIGNS: [[i32; 16]; 4] = {
    let mut signs = [[0; 16]; 4];
    let mut row = 0;
    while row < 16 {
        let mut col = 0;
        while col < 16 {
            let byte = if HAD16[row][col] == b'+' { 1 } else { 0xff };
            signs[row / 4][col] |= byte << (8 * (row % 4));
            col += 1;
        }
        row += 1;
    }
    signs
};

// U1Rotation in kernels.cu. X @ R^T uses a row of R for each output channel.
const ROTATION: [u16; 16] = {
    let mut masks = [0; 16];
    let mut row = 0;
    while row < 16 {
        let mut col = 0;
        while col < 16 {
            if HAD16[row][col] == b'-' {
                masks[row] |= 1 << col;
            }
            col += 1;
        }
        row += 1;
    }
    masks
};

#[derive(Clone, Copy)]
pub enum Fused {
    Edge,
    Compact,
    CompactGateUp,
}

impl Fused {
    fn kernel(self, m: usize, n: usize, k: usize) -> (&'static str, usize) {
        // Upstream chooses the scale precision on the merged gate/up matrix.
        // Expert's 2 x 2112 columns align to 128 and Max's 2 x 15360 hit the skinny path.
        let n = match self {
            Self::Edge if m <= 32 => return ("gemma_u1_gemm_edge_16", 16),
            Self::Edge => return ("gemma_u1_gemm_edge_64", 64),
            Self::Compact => n,
            Self::CompactGateUp => n * 2,
        };
        // u1_a16_compact.py uses FP16 products only for aligned Triton tiles.
        // The single-row reduction and long-prompt cuBLAS paths use FP32 products.
        let skinny = m == 1 && n >= 16384;
        let hybrid = m >= 512 && n.saturating_mul(k) <= 250_000_000;
        let half_scale =
            k.is_multiple_of(128) && n.is_multiple_of(if m <= 64 { 64 } else { 128 }) && !skinny && !hybrid;
        match (m <= 32, half_scale) {
            (true, true) => ("gemma_u1_gemm_compact_16", 16),
            (false, true) => ("gemma_u1_gemm_compact_64", 64),
            (true, false) => ("gemma_u1_gemm_compact_fp32_scale_16", 16),
            (false, false) => ("gemma_u1_gemm_compact_fp32_scale_64", 64),
        }
    }
}

pub struct Packed {
    codes: CudaSlice<u8>,
    scales: CudaSlice<half::f16>,
    dtype: DType,
    device: CudaDevice,
}

#[derive(Default)]
pub(super) struct Activation(Option<(TensorId, CudaSlice<u32>)>);

/// Gather packed rows in token order, sharing the full-matrix decoder and its rounding.
pub(super) fn embedding_rows(codes: &Tensor, scales: &Tensor, ids: &Tensor) -> Result<Tensor> {
    let rows = ids.dims1()?;
    let (vocab, packed_width) = codes.dims2()?;
    let width = packed_width.checked_mul(2).context("U1 embedding width overflow")?;
    ensure!(
        rows > 0
            && ids.dtype() == DType::U32
            && ids.stride() == [1]
            && width > 0
            && width.is_multiple_of(32)
            && rows.max(vocab).checked_mul(width).is_some_and(|n| n <= u32::MAX as usize)
            && scales.dims2()? == (vocab, width / 32)
            && codes.device().same_device(ids.device())
            && scales.device().same_device(ids.device()),
        "invalid U1 embedding lookup"
    );
    let device = ids.device().as_cuda_device()?;
    device.cuda_stream().context().bind_to_thread().w()?;
    let q = codes.index_select(ids, 0)?;
    let s = scales.index_select(ids, 0)?;
    let (q, q_layout) = q.storage_and_layout();
    let (s, s_layout) = s.storage_and_layout();
    let (Storage::Cuda(q), Storage::Cuda(s)) = (&*q, &*s) else { bail!("expected CUDA U1 embedding rows") };
    ensure!(
        q_layout.contiguous_offsets() == Some((0, rows * packed_width))
            && s_layout.contiguous_offsets() == Some((0, rows * (width / 32))),
        "invalid U1 embedding row layout"
    );
    unpack(device, DType::BF16, (rows, width), q.as_cuda_slice()?, s.as_cuda_slice()?)
}

fn checked_count(
    shape: (usize, usize),
    dtype: DType,
    codes: &CudaSlice<u8>,
    scales: &CudaSlice<half::f16>,
) -> Result<usize> {
    let count = shape.0.checked_mul(shape.1).context("U1 element count overflow")?;
    ensure!(
        count > 0
            && count <= u32::MAX as usize
            && count.checked_mul(dtype.size_in_bytes()).is_some()
            && shape.1.is_multiple_of(32)
            && codes.len() == count / 2
            && scales.len() == count / 32,
        "invalid CUDA U1 matrix shape {shape:?}"
    );
    Ok(count)
}

fn unpack(
    device: &CudaDevice,
    dtype: DType,
    shape: (usize, usize),
    codes: &CudaSlice<u8>,
    scales: &CudaSlice<half::f16>,
) -> Result<Tensor> {
    let count = checked_count(shape, dtype, codes, scales)?;
    let name = match dtype {
        DType::F32 => "gemma_u1_f32",
        DType::BF16 => "gemma_u1_bf16",
        DType::F16 => "gemma_u1_f16",
        dtype => bail!("unsupported CUDA U1 output {dtype:?}"),
    };
    let shape = Shape::from(shape);
    device.cuda_stream().context().bind_to_thread().w()?;
    let kernel = cu::func(device, name, "basal_fused", cu::ptx)?;
    // SAFETY: this allocation has count elements of the selected output type. The kernel initializes every
    // element on the owning stream before the storage becomes visible to Candle.
    let mut output = unsafe { device.alloc_uninit(&shape, dtype)? };
    let mut args = kernel.builder();
    let pairs = (count / 2) as u32;
    args.arg(codes).arg(scales);
    match &mut output.slice {
        CudaStorageSlice::F32(out) => args.arg(out),
        CudaStorageSlice::BF16(out) => args.arg(out),
        CudaStorageSlice::F16(out) => args.arg(out),
        _ => bail!("invalid CUDA U1 output storage"),
    };
    args.arg(&pairs).arg(&SIGNS);
    // SAFETY: both inputs are whole, CUDA-aligned allocations on this device. Each group
    // reads four u32 words and one FP16 scale, then writes 32 distinct elements in bounds.
    // U1Signs is four arrays of 16 i32 passed by value. Buffer access is tracked by the
    // builder on the owning stream and the buffers live through enqueue.
    unsafe { args.launch(cu::cfg(count / 2)) }.w()?;
    Ok(Tensor::from_storage(Storage::Cuda(output), shape, BackpropOp::none(), false))
}

impl Packed {
    pub(super) fn upload(source: &Source<'_>, dtype: DType, device: &CudaDevice) -> Result<Self> {
        // SAFETY: the source covers whole 32-element groups. Each tile fills the corresponding
        // disjoint ranges in both owned buffers. No reads precede successful upload and sync.
        let (mut codes, mut scales) =
            unsafe { (device.alloc::<u8>(source.len / 2)?, device.alloc::<half::f16>(source.len / 32)?) };
        // SAFETY: the exclusive byte view covers exactly the scale allocation. Each upload
        // writes whole little-endian FP16 values and completes on its stream before reuse.
        let mut scale_bytes = unsafe { scales.transmute_mut::<u8>(source.len / 16) }.context("U1 scale storage")?;
        source.read_tiles(|offset, q, s| {
            let q_start = offset / 2;
            let s_start = offset / 16;
            let mut q_dst = codes.try_slice_mut(q_start..q_start + q.len()).context("invalid U1 code range")?;
            let mut s_dst = scale_bytes.try_slice_mut(s_start..s_start + s.len()).context("invalid U1 scale range")?;
            let upload = device.memcpy_htod(q, &mut q_dst).and_then(|()| device.memcpy_htod(s, &mut s_dst));
            // Drain the first copy even if the second fails before reusing the host tile.
            let sync = device.synchronize();
            upload?;
            sync?;
            Ok(())
        })?;
        Ok(Self { codes, scales, dtype, device: device.clone() })
    }

    /// Hand off the same allocations to Candle for indexed rows and grouped experts.
    pub(super) fn into_tensors(self) -> (Tensor, Tensor) {
        let (q_len, s_len) = (self.codes.len(), self.scales.len());
        let q = CudaStorage::wrap_cuda_slice(self.codes, self.device.clone());
        let s = CudaStorage::wrap_cuda_slice(self.scales, self.device);
        (
            Tensor::from_storage(Storage::Cuda(q), q_len, BackpropOp::none(), false),
            Tensor::from_storage(Storage::Cuda(s), s_len, BackpropOp::none(), false),
        )
    }

    pub(super) fn unpack(&self, shape: (usize, usize)) -> Result<Tensor> {
        unpack(&self.device, self.dtype, shape, &self.codes, &self.scales)
    }

    fn rotate(&self, x: &Tensor, m: u32, k: u32) -> Result<CudaSlice<u32>> {
        // The rotation loads pairs of BF16 values as u32, including for a contiguous slice.
        let x = if x.layout().start_offset().is_multiple_of(2) { x.contiguous()? } else { x.force_contiguous()? };
        let (storage, layout) = x.storage_and_layout();
        let Storage::Cuda(input) = &*storage else { bail!("fused U1 GEMM requires CUDA activations") };
        let (start, end) = layout.contiguous_offsets().context("non-contiguous U1 input")?;
        let input = input.as_cuda_slice::<half::bf16>()?.try_slice(start..end).context("invalid U1 input range")?;
        ensure!(start.is_multiple_of(2), "unaligned U1 activation");
        rotate(&self.device, &input, m, k)
    }

    pub(super) fn gemm(
        &self,
        shape: (usize, usize),
        x: &Tensor,
        mode: Fused,
        shared: Option<&mut Activation>,
    ) -> Result<Tensor> {
        checked_count(shape, self.dtype, &self.codes, &self.scales)?;
        let (n, k) = shape;
        let (batch, tokens, width) = x.dims3()?;
        let m = batch.checked_mul(tokens).context("U1 row count overflow")?;
        ensure!(
            width == k && m > 0 && self.dtype == DType::BF16 && x.dtype() == DType::BF16,
            "fused U1 GEMM requires nonempty BF16 input of width {k}"
        );
        ensure!(
            self.device.same_device(x.device().as_cuda_device()?),
            "U1 weights and activations must share a CUDA device"
        );
        // A server thread may enter with another GPU current. Bind before looking
        // up functions in an already loaded module, including the rotation kernel.
        self.device.cuda_stream().context().bind_to_thread().w()?;
        let count = m.checked_mul(n).context("U1 output overflow")?;
        ensure!(count.checked_mul(2).is_some(), "U1 output byte count overflow");
        let (name, rows) = mode.kernel(m, n, k);
        let config = LaunchConfig {
            grid_dim: (n.div_ceil(64) as u32, u16::try_from(m.div_ceil(rows)).context("U1 grid too tall")?.into(), 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let shape = Shape::from((batch, tokens, n));
        let (m, n, k) = (m as u32, n as u32, k as u32);
        let mut local = Activation::default();
        let (source, rotated) = match &mut shared.unwrap_or(&mut local).0 {
            Some(cached) => cached,
            empty @ None => empty.insert((x.id(), self.rotate(x, m, k)?)),
        };
        ensure!(*source == x.id(), "fused U1 projections require the same shared input");
        let kernel = cu::func(&self.device, name, "basal_fused", cu::ptx)?;
        // SAFETY: the kernel initializes every element of this owned BF16 allocation
        // on the owning stream before the resulting tensor becomes visible to Candle.
        let mut output = unsafe { self.device.alloc::<half::bf16>(count)? };
        let mut args = kernel.builder();
        args.arg(&*rotated).arg(&self.codes).arg(&self.scales).arg(&mut output).arg(&m).arg(&n).arg(&k);
        // SAFETY: checked_count validates both packed allocations against [N,K]. The
        // rotation depends only on the same immutable input, checked by tensor ID.
        // All buffers are aligned CUDA allocations on this device. Each block writes
        // its own rows x 64 tile, masking M/N/K tails. Weights are immutable after
        // upload and sync. Per-call buffers live through enqueue and their use and
        // release follow the rotation on the same thread's CUDA stream.
        unsafe { args.launch(config) }.w()?;
        let output = CudaStorage::wrap_cuda_slice(output, self.device.clone());
        Ok(Tensor::from_storage(Storage::Cuda(output), shape, BackpropOp::none(), false))
    }
}

/// Callers supply a pair-aligned view of BF16 activations on this CUDA stream.
pub(in crate::gemma) fn rotate(
    dev: &CudaDevice,
    input: &CudaView<'_, half::bf16>,
    m: u32,
    k: u32,
) -> Result<CudaSlice<u32>> {
    ensure!(m > 0 && k > 0 && k.is_multiple_of(32), "invalid U1 activation dimensions");
    let padded = m.div_ceil(16).checked_mul(16).and_then(|v| v.checked_mul(k)).context("U1 activation overflow")?;
    ensure!((padded as usize).checked_mul(2).is_some(), "U1 rotation byte count overflow");
    ensure!(input.len() == (m * k) as usize, "invalid U1 activation layout");
    let kernel = cu::func(dev, "gemma_u1_rotate_bf16", "basal_fused", cu::ptx)?;
    // SAFETY: this fresh CUDA allocation holds the entire padded tile array.
    // The rotation below initializes it before its first read on the same stream.
    let mut rotated = unsafe { dev.alloc::<u32>(padded as usize / 2)? };
    let mut args = kernel.builder();
    args.arg(input).arg(&mut rotated).arg(&m).arg(&k).arg(&ROTATION);
    let config =
        LaunchConfig { grid_dim: (padded.div_ceil(4 * 16 * 16), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: four warps write disjoint 16x16 BF16 tiles, zeroing missing rows.
    // Input is an aligned M x K view, K is divisible by 32 and padded indexing
    // fits u32. U1Rotation is 16 u16s passed by value. Both buffers live through
    // enqueue and all uses and releases are ordered on this thread's CUDA stream.
    unsafe { args.launch(config) }.w()?;
    Ok(rotated)
}
