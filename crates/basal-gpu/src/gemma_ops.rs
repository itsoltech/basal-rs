//! Gemma CUDA operations with the FP16 and BF16 rounding points of the corresponding Candle paths.

use candle_core::backend::{BackendDevice, BackendStorage};
use candle_core::cuda_backend::{
    cudarc::driver::{CudaView, LaunchConfig, PushKernelArg},
    CudaDType, CudaStorageSlice, WrapErr,
};
use candle_core::{CpuStorage, CudaStorage, CustomOp1, CustomOp2, CustomOp3, Layout, Result, Shape, Tensor};

use crate::fused::cu;

// Keep the kernel name and typed buffers in sync without building a name on every launch.
macro_rules! half_kernel {
    ($input:expr, $f16:expr, $bf16:expr, |$ty:ident, $name:ident| $body:block) => {
        match &$input.slice {
            CudaStorageSlice::F16(_) => {
                type $ty = half::f16;
                let $name = $f16;
                $body
            }
            CudaStorageSlice::BF16(_) => {
                type $ty = half::bf16;
                let $name = $bf16;
                $body
            }
            _ => candle_core::bail!("Gemma fused operation requires FP16 or BF16"),
        }
    };
}

fn contiguous(layout: &Layout) -> Result<(usize, usize)> {
    layout.contiguous_offsets().ok_or_else(|| candle_core::Error::Msg("Gemma fused operand must be contiguous".into()))
}

fn view<'a, T: CudaDType>(storage: &'a CudaStorage, layout: &Layout) -> Result<CudaView<'a, T>> {
    let (start, end) = contiguous(layout)?;
    storage
        .as_cuda_slice::<T>()?
        .try_slice(start..end)
        .ok_or_else(|| candle_core::Error::Msg("Gemma fused operand exceeds CUDA storage".into()))
}

struct Rope;

impl CustomOp3 for Rope {
    fn name(&self) -> &'static str {
        "gemma-rope"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Gemma fused RoPE requires CUDA FP16 or BF16")
    }

    fn cuda_fwd(
        &self,
        x: &CudaStorage,
        xl: &Layout,
        cos: &CudaStorage,
        cl: &Layout,
        sin: &CudaStorage,
        sl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (batch, tokens, heads, dim) = xl.shape().dims4()?;
        let count = xl.shape().elem_count();
        if [batch, tokens, heads, dim].iter().any(|&d| d == 0 || d > u32::MAX as usize)
            || dim % 2 != 0
            || count > u32::MAX as usize
            || count.checked_mul(x.dtype().size_in_bytes()).is_none()
            || cl.shape().dims4()? != (1, tokens, 1, dim)
            || sl.shape() != cl.shape()
            || !x.device.same_device(&cos.device)
            || !x.device.same_device(&sin.device)
        {
            candle_core::bail!("invalid Gemma fused RoPE shape or device");
        }
        let dev = x.device.clone();
        half_kernel!(x, "gemma_rope_f16", "gemma_rope_bf16", |T, name| {
            let x = view::<T>(x, xl)?;
            let cos = view::<T>(cos, cl)?;
            let sin = view::<T>(sin, sl)?;
            // SAFETY: the kernel initializes every element of this owned output on the device's
            // stream before the returned tensor can be consumed.
            let mut output = unsafe { dev.alloc::<T>(count)? };
            let kernel = cu::func(&dev, name, "basal_fused", cu::ptx)?;
            let mut args = kernel.builder();
            let (tokens, heads, dim, count) = (tokens as u32, heads as u32, dim as u32, count as u32);
            args.arg(&x).arg(&cos).arg(&sin).arg(&mut output).arg(&tokens).arg(&heads).arg(&dim).arg(&count);
            // SAFETY: contiguous X[B,N,H,D] and cos/sin[1,N,1,D] share a device and match the kernel dtype.
            // D is positive and even, so paired features are in bounds. All indices fit u32. Each output
            // is written once. The builder tracks stream accesses and all buffers live through enqueue.
            unsafe { args.launch(LaunchConfig::for_num_elems(count)) }.w()?;
            Ok((CudaStorage::wrap_cuda_slice(output, dev), xl.shape().clone()))
        })
    }
}

pub(crate) fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    x.contiguous()?.apply_op3_no_bwd(cos, sin, &Rope)
}

enum Pointwise {
    Scale,
    GeluMul { fp32: bool },
}

impl CustomOp2 for Pointwise {
    fn name(&self) -> &'static str {
        match self {
            Self::Scale => "gemma-scale",
            Self::GeluMul { .. } => "gemma-gelu-mul",
        }
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Gemma fused pointwise operation requires CUDA FP16 or BF16")
    }

    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, rhs: &CudaStorage, rl: &Layout) -> Result<(CudaStorage, Shape)> {
        let count = xl.shape().elem_count();
        let (f16, bf16) = match self {
            Self::Scale if rl.shape().elem_count() == 1 => ("gemma_scale_f16", "gemma_scale_bf16"),
            Self::GeluMul { fp32 } if rl.shape() == xl.shape() => {
                (if *fp32 { "gemma_gelu_mul_f32_f16" } else { "gemma_gelu_mul_f16" }, "gemma_gelu_mul_bf16")
            }
            _ => candle_core::bail!("invalid Gemma fused pointwise operand shape"),
        };
        if count == 0
            || count > u32::MAX as usize
            || count.checked_mul(x.dtype().size_in_bytes()).is_none()
            || !x.device.same_device(&rhs.device)
        {
            candle_core::bail!("invalid Gemma fused pointwise shape or device");
        }
        let dev = x.device.clone();
        half_kernel!(x, f16, bf16, |T, name| {
            let x = view::<T>(x, xl)?;
            let rhs = view::<T>(rhs, rl)?;
            // SAFETY: this owned output is fully initialized by the same-stream kernel below
            // before it becomes visible through a returned tensor.
            let mut output = unsafe { dev.alloc::<T>(count)? };
            let kernel = cu::func(&dev, name, "basal_fused", cu::ptx)?;
            let mut args = kernel.builder();
            let count = count as u32;
            args.arg(&x).arg(&rhs).arg(&mut output).arg(&count);
            // SAFETY: contiguous operands share a device and match the kernel dtype. The RHS is the
            // validated scalar or a same-shaped input. Each thread writes one distinct output, and count
            // fits u32. The builder tracks stream accesses and all buffers live through enqueue.
            unsafe { args.launch(LaunchConfig::for_num_elems(count)) }.w()?;
            Ok((CudaStorage::wrap_cuda_slice(output, dev), xl.shape().clone()))
        })
    }
}

pub(crate) fn scale(x: &Tensor, scale: &Tensor) -> Result<Tensor> {
    x.contiguous()?.apply_op2_no_bwd(scale, &Pointwise::Scale)
}

/// Preserve legacy FP16 intermediates. Two-way models use FP32 GELU rounded before the product.
pub(crate) fn gelu_mul(gate: &Tensor, up: &Tensor, fp32: bool) -> Result<Tensor> {
    gate.contiguous()?.apply_op2_no_bwd(&up.contiguous()?, &Pointwise::GeluMul { fp32 })
}

struct AttentionPack {
    heads: usize,
    transpose: bool,
}

impl CustomOp1 for AttentionPack {
    fn name(&self) -> &'static str {
        "gemma-attention-pack-f32"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Gemma attention packing requires CUDA FP16 or BF16")
    }

    fn cuda_fwd(&self, x: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        let (batch, tokens, source_heads, dim) = layout.shape().dims4()?;
        let count = batch.checked_mul(self.heads).and_then(|v| v.checked_mul(tokens)).and_then(|v| v.checked_mul(dim));
        let Some(count) = count.filter(|&v| v > 0 && v <= u32::MAX as usize) else {
            candle_core::bail!("invalid Gemma attention packing size");
        };
        if source_heads == 0
            || !self.heads.is_multiple_of(source_heads)
            || layout.shape().elem_count() > u32::MAX as usize
            || count.checked_mul(std::mem::size_of::<f32>()).is_none()
        {
            candle_core::bail!("invalid Gemma attention packing heads");
        }
        let dev = x.device.clone();
        let shape = if self.transpose { (batch * self.heads, dim, tokens) } else { (batch * self.heads, tokens, dim) };
        half_kernel!(x, "gemma_attention_pack_f32", "gemma_attention_pack_bf16_f32", |T, name| {
            let input = view::<T>(x, layout)?;
            // SAFETY: the kernel initializes all count owned FP32 elements on this
            // device's stream before the returned tensor can be consumed.
            let mut output = unsafe { dev.alloc::<f32>(count)? };
            let kernel = cu::func(&dev, name, "basal_fused", cu::ptx)?;
            let mut args = kernel.builder();
            let (tokens, source_heads, heads, dim, count, transpose) = (
                tokens as u32,
                source_heads as u32,
                self.heads as u32,
                dim as u32,
                count as u32,
                u32::from(self.transpose),
            );
            args.arg(&input)
                .arg(&mut output)
                .arg(&tokens)
                .arg(&source_heads)
                .arg(&heads)
                .arg(&dim)
                .arg(&count)
                .arg(&transpose);
            // SAFETY: the contiguous [B,N,H,D] input matches the kernel dtype. Target heads are a
            // positive multiple of H. Both element counts fit u32, so mapped indices are in bounds.
            // Each thread writes one distinct FP32 output. The builder tracks stream accesses and
            // both allocations live through enqueue.
            unsafe { args.launch(LaunchConfig::for_num_elems(count)) }.w()?;
            Ok((CudaStorage::wrap_cuda_slice(output, dev), shape.into()))
        })
    }
}

/// Reorder `[B,N,H,D]`, repeat GQA heads and widen FP16 or BF16 to FP32 in one pass.
pub(crate) fn attention_pack(x: &Tensor, heads: usize, transpose: bool) -> Result<Tensor> {
    x.contiguous()?.apply_op1_no_bwd(&AttentionPack { heads, transpose })
}
