//! Device-resident U1 groups with a fresh, stream-ordered dense output for each GEMM.

use anyhow::{bail, ensure, Context, Result};
use candle_core::backend::BackendDevice;
use candle_core::cuda_backend::{
    cudarc::driver::{CudaSlice, PushKernelArg},
    CudaDevice, CudaStorageSlice, WrapErr,
};
use candle_core::{op::BackpropOp, DType, Shape, Storage, Tensor};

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

pub struct Packed {
    codes: CudaSlice<u8>,
    scales: CudaSlice<u8>,
    dtype: DType,
    device: CudaDevice,
}

impl Packed {
    pub(super) fn upload(source: &Source<'_>, dtype: DType, device: &CudaDevice) -> Result<Self> {
        // SAFETY: the source covers whole 32-element groups. Each tile fills the corresponding
        // disjoint ranges in both owned buffers. No reads precede successful upload and sync.
        let (mut codes, mut scales) =
            unsafe { (device.alloc::<u8>(source.len / 2)?, device.alloc::<u8>(source.len / 16)?) };
        source.read_tiles(|offset, q, s| {
            let q_start = offset / 2;
            let s_start = offset / 16;
            let mut q_dst = codes.try_slice_mut(q_start..q_start + q.len()).context("invalid U1 code range")?;
            let mut s_dst = scales.try_slice_mut(s_start..s_start + s.len()).context("invalid U1 scale range")?;
            let upload = device.memcpy_htod(q, &mut q_dst).and_then(|()| device.memcpy_htod(s, &mut s_dst));
            // Drain the first copy even if the second fails before reusing the host tile.
            let sync = device.synchronize();
            upload?;
            sync?;
            Ok(())
        })?;
        Ok(Self { codes, scales, dtype, device: device.clone() })
    }

    pub(super) fn unpack(&self, shape: (usize, usize)) -> Result<Tensor> {
        let count = shape.0.checked_mul(shape.1).context("U1 element count overflow")?;
        ensure!(
            count > 0
                && count <= u32::MAX as usize
                && count.checked_mul(self.dtype.size_in_bytes()).is_some()
                && shape.1.is_multiple_of(32)
                && self.codes.len() == count / 2
                && self.scales.len() == count / 16,
            "invalid CUDA U1 matrix shape {shape:?}"
        );
        let name = match self.dtype {
            DType::F32 => "gemma_u1_f32",
            DType::BF16 => "gemma_u1_bf16",
            DType::F16 => "gemma_u1_f16",
            dtype => bail!("unsupported CUDA U1 output {dtype:?}"),
        };
        let shape = Shape::from(shape);
        let kernel = cu::func(&self.device, name, "basal_fused", cu::ptx)?;
        // SAFETY: this allocation has count elements of the selected output type. The kernel initializes every
        // element on the owning stream before the storage becomes visible to Candle.
        let mut output = unsafe { self.device.alloc_uninit(&shape, self.dtype)? };
        let mut args = kernel.builder();
        let pairs = (count / 2) as u32;
        args.arg(&self.codes).arg(&self.scales);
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
}
