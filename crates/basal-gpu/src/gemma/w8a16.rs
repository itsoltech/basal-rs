//! Gemma Mini weight-only INT8. Quantize one CUDA BF16 projection at load time.
//! Only the signed codes and one FP32 scale per 128 consecutive weights survive.

use anyhow::{bail, ensure, Context, Result};
use candle_core::cuda_backend::{
    cudarc::driver::{CudaSlice, CudaView, LaunchConfig, PushKernelArg},
    CudaDevice, DeviceId, WrapErr,
};
use candle_core::{op::BackpropOp, CudaStorage, DType, Layout, Storage, Tensor};
use half::bf16;

use crate::fused::cu;

const BLOCK: usize = 128;

pub(super) struct Weight {
    codes: CudaSlice<u32>, // Four signed bytes per MMA lane, in B fragment order.
    scales: CudaSlice<f32>,
    n: usize,
    k: usize,
    device: DeviceId,
}

fn elements(rows: usize, width: usize) -> Result<usize> {
    let count = rows.checked_mul(width).context("W8A16 tensor size overflow")?;
    ensure!(count <= u32::MAX as usize && count.checked_mul(2).is_some(), "W8A16 tensor exceeds CUDA indexing");
    Ok(count)
}

fn input<'a>(dev: &CudaDevice, storage: &'a Storage, layout: &Layout, count: usize) -> Result<CudaView<'a, bf16>> {
    let Storage::Cuda(data) = storage else { bail!("W8A16 requires CUDA") };
    let start = layout.start_offset();
    ensure!(data.device.id() == dev.id() && layout.is_contiguous(), "incompatible W8A16 storage");
    ensure!(start.is_multiple_of(2), "unaligned W8A16 BF16 input");
    let end = start.checked_add(count).context("W8A16 input range overflow")?;
    data.as_cuda_slice::<bf16>()?.try_slice(start..end).context("W8A16 input exceeds CUDA storage")
}

impl Weight {
    pub(super) fn new(weight: &Tensor) -> Result<Self> {
        let (n, k) = weight.dims2()?;
        ensure!(
            n > 0 && k > 0 && n.is_multiple_of(BLOCK) && k.is_multiple_of(BLOCK),
            "W8A16 requires positive multiples of {BLOCK}, got [{n}, {k}]"
        );
        let count = elements(n, k)?;
        let groups = count / BLOCK;
        let groups_per_row = (k / BLOCK) as u32;
        let dev = weight.device().as_cuda_device()?;
        let (storage, layout) = weight.storage_and_layout();
        let src = input(dev, &storage, layout, count)?;
        let kernel = cu::func(dev, "gemma_w8a16_quantize", "basal_fused", cu::ptx)?;
        // SAFETY: the checked shape sizes both owned allocations. The same-stream
        // kernel initializes all codes and scales before either can be consumed.
        let (mut codes, mut scales) = unsafe { (dev.alloc::<u32>(count / 4)?, dev.alloc::<f32>(groups)?) };
        let mut args = kernel.builder();
        args.arg(&src).arg(&mut codes).arg(&mut scales).arg(&groups_per_row);
        let config = LaunchConfig { grid_dim: (groups as u32, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: one warp per full group of 128 contiguous BF16 values writes
        // 32 disjoint words and a single scale in a complete 32-row tile. N and K
        // are multiples of 128. All buffers live through enqueue
        // and their use and release are ordered on the owning CUDA stream.
        unsafe { args.launch(config) }.w()?;
        Ok(Self { codes, scales, n, k, device: dev.id() })
    }

    pub(super) fn project(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, tokens, k) = x.dims3()?;
        let dev = x.device().as_cuda_device()?;
        ensure!(dev.id() == self.device && k == self.k && x.dtype() == DType::BF16, "incompatible W8A16 input");
        let m = batch.checked_mul(tokens).context("W8A16 row count overflow")?;
        let shape = (batch, tokens, self.n);
        if m == 0 {
            return Ok(Tensor::zeros(shape, DType::BF16, x.device())?);
        }
        let src_count = elements(m, k)?;
        let count = elements(m, self.n)?;
        let (m, n, k) = (m as u32, self.n as u32, k as u32);
        let x = x.contiguous()?;
        let (storage, layout) = x.storage_and_layout();
        let src = input(dev, &storage, layout, src_count)?;
        let (symbol, grid, threads) = if m <= 8 && k <= 10_240 {
            ("gemma_w8a16_readout", (n / 8, 1, 1), 256)
        } else {
            // Only the cooperative activation copies require 16-byte alignment.
            let (symbol, tile, threads) = if m > 256 && layout.start_offset().is_multiple_of(8) {
                ("gemma_w8a16_large", 64, 128)
            } else {
                ("gemma_w8a16_mm", 32, 32)
            };
            // Use Z for tall inputs beyond CUDA's 65535-block Y limit.
            let rows = m.div_ceil(tile);
            let z = rows.div_ceil(65_535);
            (symbol, (n / tile, rows.div_ceil(z), z), threads)
        };
        let kernel = cu::func(dev, symbol, "basal_fused", cu::ptx)?;
        // SAFETY: this fresh BF16 allocation is exposed only after enqueue of
        // the kernel filling all M*N elements on its owning stream.
        let mut output = unsafe { dev.alloc::<bf16>(count)? };
        let mut args = kernel.builder();
        args.arg(&src).arg(&self.codes).arg(&self.scales).arg(&mut output).arg(&m).arg(&n).arg(&k);
        let config = LaunchConfig { grid_dim: grid, block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: N and K are multiples of 128. Scales are a whole CUDA allocation
        // with 32 floats per tile, aligned for float2. BF16 pairs are aligned.
        // The small kernel has eight warps per 8x8 tile and shared storage for
        // K/128 <= 80 dots. Otherwise one warp covers 32x32 or four warps
        // cover 64x64 with a 16-byte aligned input and row stride for cp.async.
        // All clamp input rows and mask stores beyond M, including any extra tile.
        // The immutable weight and input share the device. All buffers outlive
        // enqueue and the stream orders their use before release.
        unsafe { args.launch(config) }.w()?;
        let storage = CudaStorage::wrap_cuda_slice(output, dev.clone());
        Ok(Tensor::from_storage(Storage::Cuda(storage), shape, BackpropOp::none(), false))
    }
}
