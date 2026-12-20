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

enum Pack {
    Rows,
    Keys,
    OmniKeys,
}

struct AttentionPack {
    heads: usize,
    pack: Pack,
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
        let transpose = !matches!(self.pack, Pack::Rows);
        let shape = if transpose { (batch * self.heads, dim, tokens) } else { (batch * self.heads, tokens, dim) };
        let (bf16, cfg) = if matches!(self.pack, Pack::OmniKeys)
            && x.dtype() == candle_core::DType::BF16
            && batch <= 32
            && self.heads == 8
            && matches!(source_heads, 1 | 2)
            && matches!(tokens, 64 | 128 | 192 | 256)
            && matches!(dim, 256 | 512)
        {
            let cfg = LaunchConfig {
                grid_dim: ((batch * self.heads) as u32, dim as u32 / 32, tokens as u32 / 32),
                block_dim: (32, 8, 1),
                shared_mem_bytes: 0,
            };
            ("omni_pack_keys", cfg)
        } else {
            ("gemma_attention_pack_bf16_f32", LaunchConfig::for_num_elems(count as u32))
        };
        half_kernel!(x, "gemma_attention_pack_f32", bf16, |T, name| {
            let input = view::<T>(x, layout)?;
            // SAFETY: the kernel initializes all count owned FP32 elements on this
            // device's stream before the returned tensor can be consumed.
            let mut output = unsafe { dev.alloc::<f32>(count)? };
            let kernel = cu::func(&dev, name, "basal_fused", cu::ptx)?;
            let mut args = kernel.builder();
            let (tokens, source_heads, heads, dim, count, transpose) =
                (tokens as u32, source_heads as u32, self.heads as u32, dim as u32, count as u32, u32::from(transpose));
            args.arg(&input)
                .arg(&mut output)
                .arg(&tokens)
                .arg(&source_heads)
                .arg(&heads)
                .arg(&dim)
                .arg(&count)
                .arg(&transpose);
            // SAFETY: contiguous [B,N,H,D] matches the kernel dtype, target heads are a multiple
            // of H and both counts fit u32. The tiled grid covers whole disjoint 32x32 tiles
            // with eight warps per block. Both paths write each FP32 output once. The builder
            // tracks stream accesses and both allocations live through enqueue.
            unsafe { args.launch(cfg) }.w()?;
            Ok((CudaStorage::wrap_cuda_slice(output, dev), shape.into()))
        })
    }
}

/// Reorder `[B,N,H,D]`, repeat GQA heads and widen FP16 or BF16 to FP32 in one pass.
pub(crate) fn attention_pack(x: &Tensor, heads: usize, transpose: bool) -> Result<Tensor> {
    let pack = if transpose { Pack::Keys } else { Pack::Rows };
    x.contiguous()?.apply_op1_no_bwd(&AttentionPack { heads, pack })
}

pub(crate) fn omni_keys(x: &Tensor, heads: usize) -> Result<Tensor> {
    x.contiguous()?.apply_op1_no_bwd(&AttentionPack { heads, pack: Pack::OmniKeys })
}

/// BF16 inputs, FP32 accumulation and output. Scores may use packed keys
/// or a single interleaved document. Values use only the latter layout.
enum OmniProduct {
    Scores(std::ops::Range<usize>),
    Values,
}

impl CustomOp2 for OmniProduct {
    fn name(&self) -> &'static str {
        "gemma-omni-product"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Omni attention products require CUDA BF16")
    }

    fn cuda_fwd(&self, q: &CudaStorage, ql: &Layout, k: &CudaStorage, kl: &Layout) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::{
            cublas::{result, sys},
            driver::{DevicePtr, DevicePtrMut},
        };
        let (matrices, rows, inner) = ql.shape().dims3()?;
        let (tokens, dim, interleaved) = match *kl.dims() {
            [m, t, d] if m == matrices && matches!(self, Self::Scores(_)) => (t, d, false),
            [1, t, m, d] if m == matrices && m <= 2 => (t, d, true),
            _ => candle_core::bail!("invalid Omni KV layout"),
        };
        let (keys, first, columns, transpose) = match self {
            Self::Scores(range) if range.end <= tokens && inner == dim => {
                (range.len(), range.start, range.len(), sys::cublasOperation_t::CUBLAS_OP_T)
            }
            Self::Values if inner <= tokens => (inner, 0, dim, sys::cublasOperation_t::CUBLAS_OP_N),
            _ => candle_core::bail!("invalid Omni product dimensions"),
        };
        if !(1..=32).contains(&matrices)
            || !(1..=4096).contains(&rows)
            || !matches!(dim, 256 | 512)
            || keys == 0
            || tokens > 131_072
            || matrices * rows * keys > (512 << 20) / std::mem::size_of::<f32>()
            || !q.device.same_device(&k.device)
        {
            candle_core::bail!("invalid Omni attention tile");
        }
        let (leading, stride) = if interleaved { (matrices * dim, dim) } else { (dim, tokens * dim) };
        let dev = q.device.clone();
        let stream = dev.cuda_stream();
        let handle = dev.cublas_handle();
        let query = view::<half::bf16>(q, ql)?;
        let key = view::<half::bf16>(k, kl)?.slice(first * leading..);
        // SAFETY: beta=0 and the same-stream GEMM fills this entire owned allocation before use.
        let mut output = unsafe { dev.alloc::<f32>(matrices * rows * columns)? };
        let (qp, _qguard) = query.device_ptr(&stream);
        let (kp, _kguard) = key.device_ptr(&stream);
        let (out, guard) = output.device_ptr_mut(&stream);
        let (alpha, beta) = (1.0_f32, 0.0_f32);
        // SAFETY: contiguous BF16 views on one device, with the key range inside every matrix.
        // Column-major K^T Q or V P. With token-major KV, the last element touched is
        // (first + keys - 1) * leading + (matrices - 1) * dim + dim - 1, within the written prefix.
        // Packed keys instead have one complete tokens*dim matrix per head.
        // The layout bounds above keep sizes and strides within i32 and each product owns a disjoint FP32 output.
        // Host scalars and device guards live through enqueue on Candle's unchanged handle and stream.
        unsafe {
            result::gemm_strided_batched_ex(
                *handle.handle(),
                transpose,
                sys::cublasOperation_t::CUBLAS_OP_N,
                columns as i32,
                rows as i32,
                inner as i32,
                (&alpha as *const f32).cast(),
                kp as *const _,
                sys::cudaDataType::CUDA_R_16BF,
                leading as i32,
                stride as i64,
                qp as *const _,
                sys::cudaDataType::CUDA_R_16BF,
                inner as i32,
                (rows * inner) as i64,
                (&beta as *const f32).cast(),
                out as *mut _,
                sys::cudaDataType::CUDA_R_32F,
                columns as i32,
                (columns * rows) as i64,
                matrices as i32,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .w()?;
        drop(guard);
        Ok((CudaStorage::wrap_cuda_slice(output, dev), (matrices, rows, columns).into()))
    }
}

pub(crate) fn omni_scores(q: &Tensor, k: &Tensor, keys: std::ops::Range<usize>) -> Result<Tensor> {
    q.apply_op2_no_bwd(k, &OmniProduct::Scores(keys))
}

pub(crate) fn omni_values(probs: &Tensor, v: &Tensor) -> Result<Tensor> {
    probs.apply_op2_no_bwd(v, &OmniProduct::Values)
}

struct ExpertAttention {
    window: usize,
    two_way: bool,
}

impl CustomOp3 for ExpertAttention {
    fn name(&self) -> &'static str {
        "gemma-expert-attention"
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
        candle_core::bail!("Expert Compact attention requires CUDA BF16")
    }

    fn cuda_fwd(
        &self,
        q: &CudaStorage,
        ql: &Layout,
        k: &CudaStorage,
        kl: &Layout,
        v: &CudaStorage,
        vl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (batch, n, heads, dim) = ql.shape().dims4()?;
        let kv_heads = kl.shape().dims4()?.2;
        let count = ql.shape().elem_count();
        if batch != 1
            || n == 0
            || kv_heads == 0
            || heads == 0
            || heads > 65535
            || heads % kv_heads != 0
            || self.window > i32::MAX as usize
            || dim != if self.window == 0 { 512 } else { 256 }
            || kl.shape().dims4()? != (1, n, kv_heads, dim)
            || vl.shape() != kl.shape()
            || count > i32::MAX as usize
            || !q.device.same_device(&k.device)
            || !q.device.same_device(&v.device)
            || [ql, kl, vl].iter().any(|l| l.start_offset() % 2 != 0)
        {
            candle_core::bail!("invalid Expert Compact attention layout");
        }
        let dev = q.device.clone();
        let q = view::<half::bf16>(q, ql)?;
        let k = view::<half::bf16>(k, kl)?;
        let v = view::<half::bf16>(v, vl)?;
        // SAFETY: all output pairs are initialized by this stream before the tensor is returned.
        let mut output = unsafe { dev.alloc::<half::bf16>(count)? };
        let kernel = cu::func(&dev, "gemma_expert_attention", "basal_fused", cu::ptx)?;
        let mut args = kernel.builder();
        let (n, heads, kv_heads, window, full) =
            (n as i32, heads as i32, kv_heads as i32, self.window as i32, i32::from(self.two_way));
        args.arg(&q).arg(&k).arg(&v).arg(&mut output).arg(&n).arg(&heads).arg(&kv_heads).arg(&window).arg(&full);
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(16), heads as u32, dim as u32 / 256),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: contiguous pair-aligned BF16 views share a device. Each warp covers unique
        // [16,256] output tiles, masking tail rows. The checked GQA ratio and width bound K/V
        // indexing, and the count limit leaves room for padded tile indices in signed arithmetic.
        // The builder tracks the views and owned output on the device stream through enqueue.
        unsafe { args.launch(cfg) }.w()?;
        Ok((CudaStorage::wrap_cuda_slice(output, dev), ql.shape().clone()))
    }
}

pub(crate) fn expert_attention(q: &Tensor, k: &Tensor, v: &Tensor, window: usize, two_way: bool) -> Result<Tensor> {
    q.apply_op3_no_bwd(k, v, &ExpertAttention { window, two_way })?.flatten_from(2)
}

enum Bf16Norm {
    Expert(f32),
    Omni(f32),
}

impl CustomOp2 for Bf16Norm {
    fn name(&self) -> &'static str {
        match self {
            Self::Expert(_) => "gemma-expert-norm",
            Self::Omni(_) => "gemma-omni-norm",
        }
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Gemma normalization requires CUDA BF16")
    }

    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, w: &CudaStorage, wl: &Layout) -> Result<(CudaStorage, Shape)> {
        let width = wl.shape().dims1()?;
        let count = xl.shape().elem_count();
        let (name, threads, eps) = match *self {
            Self::Expert(eps) if matches!(width, 256 | 512 | 2816) => {
                ("gemma_compact_norm", if width == 2816 { 256 } else { 128 }, eps)
            }
            Self::Omni(eps) if matches!(width, 256 | 512 | 1536 | 2560) => {
                let rows = (count / width).clamp(1, 16);
                let threads = (512 >> rows.ilog2()).min(1 << (width / 4).ilog2());
                ("omni_norm", threads, eps)
            }
            _ => candle_core::bail!("unsupported Gemma norm width"),
        };
        if xl.shape().dims().last() != Some(&width)
            || count == 0
            || count > u32::MAX as usize
            || !x.device.same_device(&w.device)
        {
            candle_core::bail!("invalid Gemma BF16 norm layout");
        }
        let dev = x.device.clone();
        let x = view::<half::bf16>(x, xl)?;
        let w = view::<half::bf16>(w, wl)?;
        // SAFETY: the same-stream kernel initializes every element of this owned output.
        let mut output = unsafe { dev.alloc::<half::bf16>(count)? };
        let kernel = cu::func(&dev, name, "basal_fused", cu::ptx)?;
        let mut args = kernel.builder();
        let width = width as u32;
        args.arg(&x).arg(&w).arg(&mut output).arg(&width).arg(&eps);
        let cfg =
            LaunchConfig { grid_dim: (count as u32 / width, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: one CTA per row, with the exact thread count for each validated width.
        // The views are contiguous BF16 on this device. The stream tracks the inputs
        // and output through enqueue. Each thread writes disjoint in-bounds features.
        unsafe { args.launch(cfg) }.w()?;
        Ok((CudaStorage::wrap_cuda_slice(output, dev), xl.shape().clone()))
    }
}

pub(crate) fn expert_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    x.contiguous()?.apply_op2_no_bwd(weight, &Bf16Norm::Expert(eps))
}

pub(crate) fn omni_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    x.contiguous()?.apply_op2_no_bwd(weight, &Bf16Norm::Omni(eps))
}

struct OmniSoftmax(bool);
impl CustomOp1 for OmniSoftmax {
    fn name(&self) -> &'static str {
        "omni-softmax"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Omni softmax requires CUDA")
    }
    fn cuda_fwd(&self, s: &CudaStorage, l: &Layout) -> Result<(CudaStorage, Shape)> {
        let (_, queries, keys) = l.shape().dims3()?;
        let count = l.shape().elem_count();
        if count == 0
            || count > u32::MAX as usize
            || (queries != keys && (self.0 || queries != 1))
            || !(1..=256).contains(&keys)
        {
            candle_core::bail!("invalid Omni softmax layout");
        }
        let dev = s.device.clone();
        let scores = view::<f32>(s, l)?;
        // SAFETY: the same-stream kernel initializes all elements of this owned allocation.
        let mut output = unsafe { dev.alloc::<f32>(count)? };
        let kernel = cu::func(&dev, "omni_softmax", "basal_fused", cu::ptx)?;
        let mut args = kernel.builder();
        let n = keys as u32;
        let causal = u32::from(self.0);
        args.arg(&scores).arg(&mut output).arg(&n).arg(&causal);
        let cfg = LaunchConfig { grid_dim: (count as u32 / n, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: one warp owns each contiguous FP32 row of at most 256 scores.
        // Checked indexing covers every element once and the stream tracks both buffers.
        unsafe { args.launch(cfg) }.w()?;
        Ok((CudaStorage::wrap_cuda_slice(output, dev), l.shape().clone()))
    }
}

pub(crate) fn omni_softmax(scores: &Tensor, causal: bool) -> Result<Tensor> {
    scores.apply_op1_no_bwd(&OmniSoftmax(causal))
}
