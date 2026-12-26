//! Fused kernels as candle custom ops: Metal (kernels.metal) and CUDA (kernels.cu). Ordinary entries share arithmetic
//! and rounding points; CUDA thinking selects separate BF16 entries. Each replaces several candle element-wise
//! kernels and strided copies; projections and attention use the existing candle/MLX/cuBLAS paths.

use crate::LlamaNumerics;
#[cfg(any(target_os = "macos", feature = "cuda"))]
use candle_core::backend::BackendStorage;
#[cfg(target_os = "macos")]
use candle_core::MetalStorage;
#[cfg(feature = "cuda")]
use candle_core::{cuda_backend::CudaStorageSlice as Cs, CudaStorage};
use candle_core::{CpuStorage, CustomOp1, CustomOp2, CustomOp3, DType, Layout, Result, Shape, Tensor};

#[cfg(target_os = "macos")]
use metal::{launch, pipeline_suffix as suffix};

#[cfg_attr(
    not(any(feature = "cuda", target_os = "macos")),
    allow(dead_code, reason = "GPU kernels require contiguous layouts; the CPU fallback does not use this helper")
)]
fn contiguous(l: &Layout, what: &str) -> Result<usize> {
    match l.contiguous_offsets() {
        Some((start, _)) => Ok(start),
        None => candle_core::bail!("fused kernels: {what} must be contiguous"),
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    use candle_core::backend::BackendStorage;
    use candle_core::{DType, MetalStorage, Result};
    use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline, Library};
    use objc2_metal::MTLSize;

    const SOURCE: &str = include_str!("kernels.metal");

    static LIBRARY: Mutex<Option<Library>> = Mutex::new(None);
    static PIPELINES: OnceLock<Mutex<HashMap<String, ComputePipeline>>> = OnceLock::new();

    pub(super) fn pipeline(dev: &candle_core::MetalDevice, name: &str) -> Result<ComputePipeline> {
        let cache = PIPELINES.get_or_init(Default::default);
        if let Some(p) = cache.lock().unwrap().get(name) {
            return Ok(p.clone());
        }
        let mut lib = LIBRARY.lock().unwrap();
        if lib.is_none() {
            *lib = Some(dev.device().new_library_with_source(SOURCE, None).map_err(candle_core::Error::wrap)?);
        }
        let func = lib.as_ref().unwrap().get_function(name, None).map_err(candle_core::Error::wrap)?;
        let p = dev.device().new_compute_pipeline_state_with_function(&func).map_err(candle_core::Error::wrap)?;
        cache.lock().unwrap().insert(name.to_string(), p.clone());
        Ok(p)
    }

    pub fn pipeline_suffix(dt: DType) -> Result<&'static str> {
        match dt {
            DType::F32 => Ok("f32"),
            DType::F16 => Ok("f16"),
            DType::BF16 => Ok("bf16"),
            d => candle_core::bail!("fused kernels: unsupported dtype {d:?}"),
        }
    }

    // These kernels rely on 32-lane SIMD groups and a launch width of 256 threads.
    pub(super) fn check_simd(dev: &candle_core::MetalDevice, name: &str) -> Result<()> {
        use objc2_metal::MTLComputePipelineState;
        let p = pipeline(dev, name)?;
        if p.as_ref().threadExecutionWidth() != 32 || p.max_total_threads_per_threadgroup() < 256 {
            candle_core::bail!("{name} requires 32-lane SIMD groups and 256 threads per threadgroup");
        }
        Ok(())
    }

    /// One thread per element of `total`.
    pub fn launch(
        dev: &candle_core::MetalDevice,
        name: &str,
        inputs: &[(&MetalStorage, usize)],
        output: &candle_metal_kernels::metal::Buffer,
        consts: &[u32],
        total: usize,
    ) -> Result<()> {
        let p = pipeline(dev, name)?;
        let guard = dev.command_encoder()?;
        let enc: &ComputeCommandEncoder = guard.as_ref();
        enc.set_compute_pipeline_state(&p);
        let mut i = 0;
        for (s, off) in inputs {
            enc.set_input_buffer(i, Some(s.buffer()), off * s.dtype().size_in_bytes());
            i += 1;
        }
        enc.set_output_buffer(i, Some(output), 0);
        i += 1;
        for c in consts {
            enc.set_bytes(i, c);
            i += 1;
        }
        let width = p.max_total_threads_per_threadgroup().min(256);
        enc.dispatch_threads(MTLSize { width: total, height: 1, depth: 1 }, MTLSize { width, height: 1, depth: 1 });
        Ok(())
    }
}

#[cfg(feature = "cuda")]
pub(crate) mod cu {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use candle_core::cuda_backend::cudarc::driver::{CudaFunction, CudaStream, LaunchArgs, LaunchConfig};
    use candle_core::cuda_backend::{CudaDevice, DeviceId};

    // PTX: [(compute capability, PTX)], ascending (build.rs)
    include!(concat!(env!("OUT_DIR"), "/kernels_ptx.rs"));

    /// The compiled architecture and PTX for a GPU of compute capability `cap` (major * 10 + minor): the highest
    /// architecture not above it. None when the GPU is older than every compiled architecture.
    pub fn select(cap: u32) -> Option<(u32, &'static str)> {
        PTX.iter().rev().find(|(c, _)| *c <= cap).copied()
    }

    /// Kernel choices of one GPU: its compute capability, the PTX chosen by [`select`] and its multiprocessors.
    #[derive(Clone, Copy)]
    struct Arch {
        cap: u32,
        ptx: &'static str,
        sms: u32,
    }

    /// By CUDA ordinal (the process-visible index of the physical GPU, shared by every candle device on it): GPUs of
    /// one process may differ in architecture, so no choice of one GPU applies to another.
    static ARCHS: std::sync::OnceLock<Mutex<HashMap<usize, Arch>>> = std::sync::OnceLock::new();

    /// The kernel choices of the GPU of `dev`, queried once per GPU.
    fn arch(dev: &CudaDevice) -> candle_core::Result<Arch> {
        use candle_core::cuda_backend::cudarc::driver::sys::CUdevice_attribute as A;
        use candle_core::cuda_backend::WrapErr;
        let stream = dev.cuda_stream();
        let ctx = stream.context();
        let mut archs = ARCHS.get_or_init(Default::default).lock().unwrap();
        if let Some(a) = archs.get(&ctx.ordinal()) {
            return Ok(*a);
        }
        let major = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).w()?;
        let minor = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).w()?;
        let cap = (major * 10 + minor) as u32;
        let Some((_, ptx)) = select(cap) else {
            candle_core::bail!("no kernels of this build for compute capability {major}.{minor}");
        };
        let sms = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).w()? as u32;
        Ok(*archs.entry(ctx.ordinal()).or_insert(Arch { cap, ptx, sms }))
    }

    /// Streaming multiprocessors of the GPU of `dev`.
    pub fn sm_count(dev: &CudaDevice) -> candle_core::Result<u32> {
        Ok(arch(dev)?.sms)
    }

    /// The compute_90a PTX with the Hopper attention, when the build has it and the GPU of `dev` is of compute
    /// capability 9.0.
    pub fn ptx_90a(dev: &CudaDevice) -> candle_core::Result<Option<&'static str>> {
        let cap = arch(dev)?.cap;
        Ok(PTX_90A.filter(|_| cap == 90))
    }

    /// The PTX of the GPU of `dev` ([`select`]).
    pub fn ptx(dev: &CudaDevice) -> candle_core::Result<&'static str> {
        Ok(arch(dev)?.ptx)
    }

    /// One thread per element of `n`.
    pub fn cfg(n: usize) -> LaunchConfig {
        LaunchConfig::for_num_elems(n as u32)
    }

    /// A kernel of a module and the device's stream to launch it on.
    pub struct Kernel {
        func: CudaFunction,
        stream: std::sync::Arc<CudaStream>,
        /// looked up now for the first time on this device: function attributes are still to be set
        pub fresh: bool,
    }

    impl std::ops::Deref for Kernel {
        type Target = CudaFunction;
        fn deref(&self) -> &CudaFunction {
            &self.func
        }
    }

    impl Kernel {
        pub fn builder(&self) -> LaunchArgs<'_> {
            self.stream.launch_builder(&self.func)
        }
    }

    type Funcs = HashMap<(DeviceId, &'static str, String), CudaFunction>;
    static FUNCS: std::sync::OnceLock<Mutex<Funcs>> = std::sync::OnceLock::new();

    /// The kernel `name` of `module` (loaded the first time from the PTX `ptx` returns for the GPU of `dev`, e.g.
    /// [`ptx`]), looked up once per device: candle's `get_or_load_custom_func` asks the driver for the function on
    /// every call, several hundred times per forward.
    pub fn func(
        dev: &CudaDevice,
        name: &str,
        module: &'static str,
        ptx: impl FnOnce(&CudaDevice) -> candle_core::Result<&'static str>,
    ) -> candle_core::Result<Kernel> {
        let key = (dev.id(), module, name.to_string());
        let mut funcs = FUNCS.get_or_init(Default::default).lock().unwrap();
        let fresh = !funcs.contains_key(&key);
        if fresh {
            let f = dev.get_or_load_custom_func(name, module, ptx(dev)?)?.into_cuda_function();
            funcs.insert(key.clone(), f);
        }
        Ok(Kernel { func: funcs[&key].clone(), stream: dev.cuda_stream(), fresh })
    }
}

/// Run `$body` with `$t` bound to the Rust element type and `$s` to the kernel suffix of `$dt` (f32, f16, bf16).
#[cfg(feature = "cuda")]
macro_rules! by_dtype {
    ($dt:expr, |$t:ident, $s:ident| $body:expr) => {
        match $dt {
            DType::F32 => {
                type $t = f32;
                const $s: &str = "f32";
                $body
            }
            DType::F16 => {
                type $t = half::f16;
                const $s: &str = "f16";
                $body
            }
            DType::BF16 => {
                type $t = half::bf16;
                const $s: &str = "bf16";
                $body
            }
            d => candle_core::bail!("fused kernels: unsupported dtype {d:?}"),
        }
    };
}

/// The typed device slice of `$st` (a `CudaStorage`) for the element type `$t`, from offset `$off`.
#[cfg(feature = "cuda")]
macro_rules! view {
    ($st:expr, $t:ty, $off:expr) => {
        <$t as candle_core::cuda_backend::CudaDType>::as_cuda_slice(&$st)?.slice($off..)
    };
}

fn no_cpu() -> Result<(CpuStorage, Shape)> {
    candle_core::bail!("fused kernels run on Metal or CUDA only")
}

/// Pointwise and row-wise operations for single Omni Mini prompts.
#[cfg(target_os = "macos")]
pub(crate) enum MiniOp {
    Norm(f32),
    GeluMul,
}

#[cfg(target_os = "macos")]
impl CustomOp2 for MiniOp {
    fn name(&self) -> &'static str {
        match self {
            Self::Norm(_) => "mini_norm",
            Self::GeluMul => "mini_gelu_mul",
        }
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }

    fn metal_fwd(&self, x: &MetalStorage, xl: &Layout, w: &MetalStorage, wl: &Layout) -> Result<(MetalStorage, Shape)> {
        let dev = x.device();
        let len = xl.shape().elem_count();
        if !(1..=u32::MAX as usize).contains(&len)
            || !matches!(x.dtype(), DType::BF16 | DType::F16)
            || w.dtype() != x.dtype()
            || w.device().id() != dev.id()
        {
            candle_core::bail!("{}: incompatible size, dtype or device", self.name());
        }
        let name = format!("{}_{}", self.name(), suffix(x.dtype())?);
        let inputs = [(x, contiguous(xl, "input")?), (w, contiguous(wl, "weight or up")?)];
        let (threads, params) = match *self {
            Self::Norm(eps) => {
                let width = wl.shape().dims1()?;
                if !matches!(width, 256 | 512 | 2560) || xl.dims().last() != Some(&width) {
                    candle_core::bail!("Mini RMSNorm: incompatible width");
                }
                metal::check_simd(dev, &name)?;
                (len / width * 32, Some([width as u32, eps.to_bits()]))
            }
            Self::GeluMul => {
                if xl.dims() != wl.dims() {
                    candle_core::bail!("Mini GELU: gate and up shapes differ");
                }
                (len, None)
            }
        };
        let out = dev.new_buffer_builder().with_size_for(len, x.dtype()).with_label(self.name()).build()?;
        launch(dev, &name, &inputs, &out, params.as_ref().map_or(&[][..], |v| v.as_slice()), threads)?;
        Ok((MetalStorage::new(out, dev.clone(), len, x.dtype()), xl.shape().clone()))
    }
}

#[cfg(target_os = "macos")]
pub(crate) enum MiniNormAdd {
    Ple { factor: f32, eps: f32 },
    Residual { eps: f32 },
}

#[cfg(target_os = "macos")]
impl CustomOp3 for MiniNormAdd {
    fn name(&self) -> &'static str {
        match self {
            Self::Ple { .. } => "mini_ple_f16",
            Self::Residual { .. } => "mini_residual_f16",
        }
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
        no_cpu()
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        xl: &Layout,
        add: &MetalStorage,
        al: &Layout,
        w: &MetalStorage,
        wl: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let dev = x.device();
        let total = xl.shape().elem_count();
        let inputs = [(x, contiguous(xl, "input")?), (add, contiguous(al, "addend")?), (w, contiguous(wl, "weight")?)];
        let (ple, residual);
        let (width, params): (usize, &[u32]) = match *self {
            Self::Ple { factor, eps } => {
                ple = [factor.to_bits(), eps.to_bits()];
                (256, &ple)
            }
            Self::Residual { eps } => {
                if inputs.iter().any(|(_, offset)| !offset.is_multiple_of(4)) {
                    candle_core::bail!("Mini residual requires half4 alignment");
                }
                residual = [eps.to_bits()];
                (2560, &residual)
            }
        };
        if xl.dims().last() != Some(&width)
            || al.dims() != xl.dims()
            || wl.dims() != [width]
            || !(width..=u32::MAX as usize).contains(&total)
            || inputs.iter().any(|(s, _)| s.dtype() != DType::F16 || s.device().id() != dev.id())
        {
            candle_core::bail!("{}: incompatible shapes, dtype or device", self.name());
        }
        metal::check_simd(dev, self.name())?;
        let out = dev.new_buffer_builder().with_size_for(total, DType::F16).with_label(self.name()).build()?;
        launch(dev, self.name(), &inputs, &out, params, total / width * 32)?;
        Ok((MetalStorage::new(out, dev.clone(), total, DType::F16), xl.shape().clone()))
    }
}

/// Four-tap depthwise convolution and SiLU on the current rows plus three history rows.
#[cfg(target_os = "macos")]
pub(crate) struct PicoConv;

#[cfg(target_os = "macos")]
impl CustomOp2 for PicoConv {
    fn name(&self) -> &'static str {
        "pico_conv_f32"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }

    fn metal_fwd(&self, x: &MetalStorage, xl: &Layout, w: &MetalStorage, wl: &Layout) -> Result<(MetalStorage, Shape)> {
        let dev = x.device();
        let (rows, channels) = xl.shape().dims2()?;
        if !(4..=crate::qwen35::CHUNK + 3).contains(&rows)
            || !(1..=3 * 16 * 128).contains(&channels)
            || wl.shape().dims() != [channels, 4]
            || x.dtype() != DType::F32
            || w.dtype() != DType::F32
            || w.device().id() != dev.id()
        {
            candle_core::bail!("Pico convolution: incompatible shapes, dtype or device");
        }
        let total = (rows - 3) * channels;
        let out = dev.new_buffer_builder().with_size_for(total, DType::F32).with_label(self.name()).build()?;
        launch(
            dev,
            self.name(),
            &[(x, contiguous(xl, "history and input")?), (w, contiguous(wl, "conv weights")?)],
            &out,
            &[channels as u32],
            total,
        )?;
        Ok((MetalStorage::new(out, dev.clone(), total, DType::F32), Shape::from((rows - 3, channels))))
    }
}

/// The stored state is [head, value, key]. Only the zero initial state
/// and outputs of this operation are used as recurrent inputs.
#[cfg(target_os = "macos")]
pub(crate) struct PicoDelta;

#[cfg(target_os = "macos")]
impl CustomOp3 for PicoDelta {
    fn name(&self) -> &'static str {
        "pico_delta_f32"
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
        no_cpu()
    }

    fn metal_fwd(
        &self,
        qkv: &MetalStorage,
        ql: &Layout,
        gates: &MetalStorage,
        gl: &Layout,
        state: &MetalStorage,
        sl: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let dev = qkv.device();
        let (planes, n, heads, dim) = ql.shape().dims4()?;
        if (planes, heads, dim) != (3, 16, 128)
            || !(1..=crate::qwen35::CHUNK).contains(&n)
            || gl.shape().dims() != [2, n, heads]
            || sl.shape().dims() != [heads, dim, dim]
            || [qkv, gates, state].iter().any(|s| s.dtype() != DType::F32 || s.device().id() != dev.id())
        {
            candle_core::bail!("Pico DeltaNet: incompatible shapes, dtype or device");
        }
        metal::check_simd(dev, self.name())?;
        let total = (n + dim) * heads * dim;
        let out = dev.new_buffer_builder().with_size_for(total, DType::F32).with_label(self.name()).build()?;
        launch(
            dev,
            self.name(),
            &[(qkv, contiguous(ql, "qkv")?), (gates, contiguous(gl, "gates")?), (state, contiguous(sl, "state")?)],
            &out,
            &[n as u32],
            heads * dim * 32,
        )?;
        Ok((MetalStorage::new(out, dev.clone(), total, DType::F32), Shape::from((n + dim, heads, dim))))
    }
}

// Declared after `by_dtype!` and `view!`, which the Qwen3.5 operations use through textual macro scope.
#[cfg(feature = "cuda")]
mod qwen35;
#[cfg(feature = "cuda")]
pub(crate) use qwen35::{
    qwen35_attention, qwen35_attention_scores, qwen35_conv, qwen35_gated_norm, qwen35_norm, qwen35_prepare,
    qwen35_recurrent, qwen35_recurrent_packed, qwen35_swiglu,
};

/// Thinking inputs already include the GEMM bias; ordinary consumers require it here.
fn check_numerics(numerics: LlamaNumerics, x: &Tensor, bias: Option<&Tensor>) -> Result<()> {
    if (numerics == LlamaNumerics::ThinkBf16) != bias.is_none() {
        candle_core::bail!("fused numerics: ThinkBf16 requires no bias, Ordinary requires a bias");
    }
    if numerics == LlamaNumerics::ThinkBf16 && (x.dtype() != DType::BF16 || !x.device().is_cuda()) {
        candle_core::bail!("ThinkBf16 requires CUDA BF16 activations");
    }
    Ok(())
}

#[cfg_attr(not(feature = "cuda"), expect(dead_code, reason = "numerics selects CUDA entry points only"))]
struct BiasSiluMul(LlamaNumerics);

impl CustomOp2 for BiasSiluMul {
    fn name(&self) -> &'static str {
        "bias-silu-mul"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, gu: &CudaStorage, gl: &Layout, b: &CudaStorage, bl: &Layout) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::{cudarc::driver::PushKernelArg, WrapErr};
        let (m, two_i) = gl.shape().dims2()?;
        let i = two_i / 2;
        let total = m * i;
        let dev = gu.device.clone();
        let (go, bo) = (contiguous(gl, "gate_up")?, contiguous(bl, "bias")?);
        let st = by_dtype!(gu.dtype(), |T, S| {
            let (g, bb) = (view!(gu, T, go), view!(b, T, bo));
            // SAFETY: every element is written by the kernel.
            let out = unsafe { dev.alloc::<T>(total)? };
            // 8 outputs per thread with 16-byte accesses when the layout allows it (same arithmetic per element)
            let vec8 = S != "f32" && i % 8 == 0 && go % 8 == 0 && bo % 8 == 0;
            let name = if self.0 == LlamaNumerics::ThinkBf16 {
                if vec8 {
                    "silu_mul8_tb_bf16".into()
                } else {
                    "silu_mul_tb_bf16".into()
                }
            } else if vec8 {
                format!("bias_silu_mul8_{S}")
            } else {
                format!("bias_silu_mul_{S}")
            };
            let f = cu::func(&dev, &name, "basal_fused", cu::ptx)?;
            let mut a = f.builder();
            let threads = if vec8 { total / 8 } else { total };
            let (i_, n_) = (i as u32, threads as u32);
            a.arg(&g).arg(&bb).arg(&out).arg(&i_).arg(&n_);
            // The 256-thread f16 vec8 launch improved the measured H100 4.5B forwards. Keep other paths at
            // 1024 threads; the override permits controlled comparisons with the original launch.
            static BLOCK: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
            let block = (*BLOCK.get_or_init(|| match crate::plan::DiagnosticOverrides::process().silu_block() {
                Some("128") => Some(128),
                Some("256") => Some(256),
                Some("512") => Some(512),
                Some("1024") => Some(1024),
                _ => None,
            }))
            .unwrap_or(if vec8 && S == "f16" && cu::ptx_90a(&dev)?.is_some() { 256 } else { 1024 });
            let cfg = candle_core::cuda_backend::cudarc::driver::LaunchConfig {
                grid_dim: ((threads as u32).div_ceil(block), 1, 1),
                block_dim: (block, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: argument types and counts match the kernel signature; with vec8 every operand offset and I are
            // multiples of 8 elements (16 bytes), as the kernel's 16-byte accesses need. All block sizes cover every
            // output once; arguments and output live through the launch on the owning device's stream.
            unsafe { a.launch(cfg) }.w()?;
            <T as candle_core::cuda_backend::CudaDType>::wrap_cuda_slice(out, dev.clone())
        });
        Ok((st, Shape::from((m, i))))
    }
    #[cfg(target_os = "macos")]
    fn metal_fwd(
        &self,
        gu: &MetalStorage,
        gl: &Layout,
        b: &MetalStorage,
        bl: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let (m, two_i) = gl.shape().dims2()?;
        let i = two_i / 2;
        let dev = gu.device();
        let total = m * i;
        let out = dev.new_buffer_builder().with_size_for(total, gu.dtype()).with_label("bias_silu_mul").build()?;
        let name = format!("bias_silu_mul_{}", suffix(gu.dtype())?);
        launch(
            dev,
            &name,
            &[(gu, contiguous(gl, "gate_up")?), (b, contiguous(bl, "bias")?)],
            &out,
            &[i as u32, total as u32],
            total,
        )?;
        Ok((MetalStorage::new(out, dev.clone(), total, gu.dtype()), Shape::from((m, i))))
    }
}

/// Ordinary: `silu(gate + b_gate) * (up + b_up)` for `gu = [M, 2I]`, `bias = [2I]`.
/// ThinkBf16: bias-free BF16 gu, f32 SiLU through the multiply and one final BF16 store.
pub(crate) fn bias_silu_mul(gu: &Tensor, bias: Option<&Tensor>, numerics: LlamaNumerics) -> Result<Tensor> {
    check_numerics(numerics, gu, bias)?;
    // The thinking entry never reads the bias pointer. Borrow gu as the unused CustomOp operand.
    gu.apply_op2_no_bwd(bias.unwrap_or(gu), &BiasSiluMul(numerics))
}

/// Ordinary: `(T(x + T(y + b)), RMSNorm(that) * alpha)` in one CUDA kernel: the residual add and the RMSNorm
/// of the next block, bitwise as [`bias_residual`] followed by candle's `rms_norm` (same arithmetic and summation
/// order), with one read of the residual stream instead of two. Returns (x, normed) as views of one [2, M, H] buffer.
/// ThinkBf16 end: f32 x plus BF16 y, no bias, variance/norm from the unrounded sum, both outputs BF16.
#[cfg(feature = "cuda")]
pub(crate) fn residual_rmsnorm(
    x: &Tensor,
    y: &Tensor,
    b: Option<&Tensor>,
    alpha: &Tensor,
    eps: f32,
    numerics: LlamaNumerics,
) -> Result<(Tensor, Tensor)> {
    check_numerics(numerics, y, b)?;
    let out = if numerics == LlamaNumerics::ThinkBf16 {
        if x.dtype() != DType::F32 {
            candle_core::bail!("ThinkBf16 end residual requires f32 s0");
        }
        check_think_residual(x, y, alpha)?;
        x.apply_op2_no_bwd(y, &ThinkResidualNorm { alpha: alpha.clone(), eps, normed: None })?
    } else {
        if x.dtype() != y.dtype() {
            candle_core::bail!("Ordinary residual dtypes must match");
        }
        residual_rmsnorm_buf(
            x,
            y,
            b.ok_or_else(|| candle_core::Error::Msg("ordinary residual bias".into()))?,
            alpha,
            eps,
        )?
    };
    Ok((out.get(0)?, out.get(1)?))
}

/// [`residual_rmsnorm`] as its one `[2, M, H]` buffer (x in row 0, normed in row 1), contiguous from offset 0: the
/// activations a layer split moves to the next GPU in one copy.
#[cfg(feature = "cuda")]
pub fn residual_rmsnorm_buf(x: &Tensor, y: &Tensor, b: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    x.apply_op3_no_bwd(y, b, &ResidualRmsNorm { alpha: alpha.clone(), eps })
}

#[cfg(feature = "cuda")]
struct ResidualRmsNorm {
    alpha: Tensor,
    eps: f32,
}

#[cfg(feature = "cuda")]
impl CustomOp3 for ResidualRmsNorm {
    fn name(&self) -> &'static str {
        "residual-rmsnorm"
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
        no_cpu()
    }
    fn cuda_fwd(
        &self,
        x: &CudaStorage,
        xl: &Layout,
        y: &CudaStorage,
        yl: &Layout,
        b: &CudaStorage,
        bl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        use candle_core::backend::BackendDevice;
        use candle_core::cuda_backend::{
            cudarc::driver::{LaunchConfig, PushKernelArg},
            WrapErr,
        };
        let (m, h) = xl.shape().dims2()?;
        let dev = x.device.clone();
        let (xo, yo, bo) = (contiguous(xl, "x")?, contiguous(yl, "y")?, contiguous(bl, "bias")?);
        let (ast, al) = self.alpha.storage_and_layout();
        let candle_core::Storage::Cuda(acs) = &*ast else {
            candle_core::bail!("residual-rmsnorm: alpha must be on the CUDA device");
        };
        // alpha is read through a raw pointer, outside candle's operand device check: it must be on x's GPU
        if acs.device.location() != dev.location() {
            candle_core::bail!(
                "residual-rmsnorm: alpha on {:?}, x on {:?} (one GPU expected)",
                acs.device.location(),
                dev.location()
            );
        }
        let ao = contiguous(al, "alpha")?;
        let st = by_dtype!(x.dtype(), |T, S| {
            let (xv, yv, bv, av) = (view!(x, T, xo), view!(y, T, yo), view!(b, T, bo), view!(acs, T, ao));
            // SAFETY: the kernel writes all 2 * m * h elements (both halves of every row).
            let out = unsafe { dev.alloc::<T>(2 * m * h)? };
            static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let keep = *KEEP.get_or_init(|| crate::plan::DiagnosticOverrides::process().norm() == Some("register"))
                && (1024..=8192).contains(&h);
            let name = if keep { format!("residual_rmsnorm_keep_{S}") } else { format!("residual_rmsnorm_{S}") };
            let f = cu::func(&dev, &name, "basal_fused", cu::ptx)?;
            let mut a = f.builder();
            let (h_, m_, eps) = (h as u32, m as u32, self.eps);
            a.arg(&xv).arg(&yv).arg(&bv).arg(&av).arg(&out).arg(&h_).arg(&m_).arg(&eps);
            // the block size of candle's rmsnorm, on which the summation order depends
            let bs = if h < 1024 { 32 } else { 1024 };
            let cfg = LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (bs, 1, 1), shared_mem_bytes: 0 };
            // SAFETY: argument types and counts match the kernel signature; one block per row of m. The keep
            // variant gets 1024 threads and H <= 8192, so its eight values per thread cover the row. Arguments and
            // output live through the launch on the owning device's stream.
            unsafe { a.launch(cfg) }.w()?;
            <T as candle_core::cuda_backend::CudaDType>::wrap_cuda_slice(out, dev.clone())
        });
        Ok((st, Shape::from((2, m, h))))
    }
}

#[cfg(feature = "cuda")]
fn check_think_residual(x: &Tensor, y: &Tensor, alpha: &Tensor) -> Result<()> {
    let (m, h) = x.dims2()?;
    if m == 0
        || h == 0
        || y.dims() != [m, h]
        || alpha.dims() != [h]
        || y.dtype() != DType::BF16
        || alpha.dtype() != DType::BF16
        || !x.device().is_cuda()
        || x.device().location() != y.device().location()
        || x.device().location() != alpha.device().location()
        || !x.is_contiguous()
        || !y.is_contiguous()
        || !alpha.is_contiguous()
    {
        candle_core::bail!("thinking residual requires contiguous CUDA [M,H] operands and BF16 alpha[H] on one device");
    }
    Ok(())
}

/// C3' mid: keep f32(o + r) through the MLP, with a separate BF16 normalized output.
#[cfg(feature = "cuda")]
pub(crate) fn residual_rmsnorm_mid(r: &Tensor, o: &Tensor, alpha: &Tensor, eps: f32) -> Result<(Tensor, Tensor)> {
    check_think_residual(r, o, alpha)?;
    if r.dtype() != DType::BF16 {
        candle_core::bail!("thinking mid residual requires BF16 r");
    }
    // SAFETY: the mid kernel writes every element of this local output on the same per-thread stream. The local
    // and the op's clone retain its storage through enqueue; it is returned alongside s0 and never read early.
    let normed = unsafe { Tensor::empty(r.shape(), DType::BF16, r.device())? };
    let s0 = r.apply_op2_no_bwd(o, &ThinkResidualNorm { alpha: alpha.clone(), eps, normed: Some(normed.clone()) })?;
    Ok((s0, normed))
}

#[cfg(feature = "cuda")]
struct ThinkResidualNorm {
    alpha: Tensor,
    eps: f32,
    /// Some: mid kernel, with this separate BF16 output. None: end kernel, one `[2,M,H]` BF16 buffer.
    normed: Option<Tensor>,
}

#[cfg(feature = "cuda")]
impl CustomOp2 for ThinkResidualNorm {
    fn name(&self) -> &'static str {
        "thinking-residual-rmsnorm"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, y: &CudaStorage, yl: &Layout) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::{
            cudarc::driver::{LaunchConfig, PushKernelArg},
            WrapErr,
        };
        let (m, h) = xl.shape().dims2()?;
        let dev = x.device.clone();
        let (ast, al) = self.alpha.storage_and_layout();
        let candle_core::Storage::Cuda(alpha) = &*ast else {
            candle_core::bail!("thinking alpha must be CUDA");
        };
        let av = view!(alpha, half::bf16, contiguous(al, "alpha")?);
        let yv = view!(y, half::bf16, contiguous(yl, "y")?);
        let (h_, m_, eps) = (h as u32, m as u32, self.eps);
        let cfg = LaunchConfig {
            grid_dim: (m_, 1, 1),
            block_dim: (if h < 1024 { 32 } else { 1024 }, 1, 1),
            shared_mem_bytes: 0,
        };
        if let Some(normed) = &self.normed {
            let (nst, nl) = normed.storage_and_layout();
            let candle_core::Storage::Cuda(ns) = &*nst else {
                candle_core::bail!("thinking norm output must be CUDA");
            };
            let nv = view!(ns, half::bf16, contiguous(nl, "normed")?);
            let xv = view!(x, half::bf16, contiguous(xl, "r")?);
            // SAFETY: the mid kernel initializes all m*h f32 values before either output is consumed.
            let out = unsafe { dev.alloc::<f32>(m * h)? };
            let f = cu::func(&dev, "residual_rmsnorm_tb_mid_bf16", "basal_fused", cu::ptx)?;
            let mut a = f.builder();
            a.arg(&xv).arg(&yv).arg(&av).arg(&out).arg(&nv).arg(&h_).arg(&m_).arg(&eps);
            // SAFETY: wrappers validate contiguous shapes/dtypes/device. One block writes each row of s0 and
            // normed, on the same PTDS. Both output owners and all input/alpha storage borrows outlive launch.
            unsafe { a.launch(cfg) }.w()?;
            Ok((CudaStorage { slice: Cs::F32(out), device: dev }, Shape::from((m, h))))
        } else {
            let xv = view!(x, f32, contiguous(xl, "s0")?);
            // SAFETY: the end kernel writes all elements of both halves of this output.
            let out = unsafe { dev.alloc::<half::bf16>(2 * m * h)? };
            let f = cu::func(&dev, "residual_rmsnorm_tb_end_bf16", "basal_fused", cu::ptx)?;
            let mut a = f.builder();
            a.arg(&xv).arg(&yv).arg(&av).arg(&out).arg(&h_).arg(&m_).arg(&eps);
            // SAFETY: f32 s0, BF16 y/alpha and [2,M,H] BF16 out match the signature and validated layouts.
            // One block per row initializes both halves; all owners live through launch on the owning PTDS.
            unsafe { a.launch(cfg) }.w()?;
            Ok((CudaStorage { slice: Cs::BF16(out), device: dev }, Shape::from((2, m, h))))
        }
    }
}

struct BiasResidual;

impl CustomOp3 for BiasResidual {
    fn name(&self) -> &'static str {
        "bias-residual"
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
        no_cpu()
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        x: &CudaStorage,
        xl: &Layout,
        y: &CudaStorage,
        yl: &Layout,
        b: &CudaStorage,
        bl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::{cudarc::driver::PushKernelArg, WrapErr};
        let (_, h) = xl.shape().dims2()?;
        let total = xl.shape().elem_count();
        let dev = x.device.clone();
        let (xo, yo, bo) = (contiguous(xl, "x")?, contiguous(yl, "y")?, contiguous(bl, "bias")?);
        let st = by_dtype!(x.dtype(), |T, S| {
            let (xv, yv, bv) = (view!(x, T, xo), view!(y, T, yo), view!(b, T, bo));
            // SAFETY: every element is written by the kernel.
            let out = unsafe { dev.alloc::<T>(total)? };
            let f = cu::func(&dev, &format!("bias_residual_{S}"), "basal_fused", cu::ptx)?;
            let mut a = f.builder();
            let (h_, n_) = (h as u32, total as u32);
            a.arg(&xv).arg(&yv).arg(&bv).arg(&out).arg(&h_).arg(&n_);
            // SAFETY: argument types and counts match the kernel signature.
            unsafe { a.launch(cu::cfg(total)) }.w()?;
            <T as candle_core::cuda_backend::CudaDType>::wrap_cuda_slice(out, dev.clone())
        });
        Ok((st, xl.shape().clone()))
    }
    #[cfg(target_os = "macos")]
    fn metal_fwd(
        &self,
        x: &MetalStorage,
        xl: &Layout,
        y: &MetalStorage,
        yl: &Layout,
        b: &MetalStorage,
        bl: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let (_, h) = xl.shape().dims2()?;
        let total = xl.shape().elem_count();
        let dev = x.device();
        let out = dev.new_buffer_builder().with_size_for(total, x.dtype()).with_label("bias_residual").build()?;
        let name = format!("bias_residual_{}", suffix(x.dtype())?);
        let ins = [(x, contiguous(xl, "x")?), (y, contiguous(yl, "y")?), (b, contiguous(bl, "bias")?)];
        launch(dev, &name, &ins, &out, &[h as u32, total as u32], total)?;
        Ok((MetalStorage::new(out, dev.clone(), total, x.dtype()), xl.shape().clone()))
    }
}

/// `x + (y + b)` with `x, y = [M, H]`, `b = [H]`.
pub fn bias_residual(x: &Tensor, y: &Tensor, b: &Tensor) -> Result<Tensor> {
    x.apply_op3_no_bwd(y, b, &BiasResidual)
}

#[derive(Clone, Copy)]
pub struct HeadDims {
    pub b: usize,
    pub l: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
}

#[cfg_attr(
    not(any(feature = "cuda", target_os = "macos")),
    allow(dead_code, reason = "Head dimensions are read by GPU kernels; the CPU implementation is unsupported")
)]
struct QkvRope {
    d: HeadDims,
    #[cfg_attr(not(feature = "cuda"), expect(dead_code, reason = "selects the CUDA thinking entry only"))]
    numerics: LlamaNumerics,
    /// CUDA: device address of the f16 `[K hi | K lo | V hi | V lo]` buffer (0: none) and the kernel's QR_* flags
    #[cfg_attr(not(feature = "cuda"), expect(dead_code, reason = "read by the CUDA kernel only"))]
    hl: u64,
    #[cfg_attr(not(feature = "cuda"), expect(dead_code, reason = "read by the CUDA kernel only"))]
    flags: u32,
}

impl CustomOp3 for QkvRope {
    fn name(&self) -> &'static str {
        "qkv-rope"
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
        no_cpu()
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        qkv: &CudaStorage,
        ql: &Layout,
        b: &CudaStorage,
        bl: &Layout,
        cs: &CudaStorage,
        cl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::{cudarc::driver::PushKernelArg, WrapErr};
        let d = self.d;
        let n = d.b * d.l * (d.nh + 2 * d.nkv) * d.hd;
        let dev = qkv.device.clone();
        let (qo, bo, co) = (contiguous(ql, "qkv")?, contiguous(bl, "bias")?, contiguous(cl, "cos/sin")?);
        let csv = view!(cs, f32, co);
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<f32>(n)? };
        by_dtype!(qkv.dtype(), |T, S| {
            let (qv, bv) = (view!(qkv, T, qo), view!(b, T, bo));
            let name = if self.numerics == LlamaNumerics::ThinkBf16 {
                "qkv_rope_tb_bf16".into()
            } else {
                format!("qkv_rope_{S}")
            };
            let f = cu::func(&dev, &name, "basal_fused", cu::ptx)?;
            let mut a = f.builder();
            let c = [d.b as u32, d.l as u32, d.nh as u32, d.nkv as u32, d.hd as u32];
            a.arg(&qv).arg(&bv).arg(&csv).arg(&out).arg(&c[0]).arg(&c[1]).arg(&c[2]).arg(&c[3]).arg(&c[4]);
            a.arg(&self.hl).arg(&self.flags);
            // SAFETY: argument types and counts match the kernel signature.
            unsafe { a.launch(cu::cfg(n / 2)) }.w()?;
        });
        Ok((CudaStorage { slice: Cs::F32(out), device: dev }, Shape::from((n,))))
    }
    #[cfg(target_os = "macos")]
    fn metal_fwd(
        &self,
        qkv: &MetalStorage,
        ql: &Layout,
        b: &MetalStorage,
        bl: &Layout,
        cs: &MetalStorage,
        cl: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let d = self.d;
        if cs.dtype() != DType::F32 {
            candle_core::bail!("qkv_rope: cos/sin must be f32");
        }
        let n = d.b * d.l * (d.nh + 2 * d.nkv) * d.hd;
        let dev = qkv.device();
        let out = dev.new_buffer_builder().with_size_for(n, DType::F32).with_label("qkv_rope").build()?;
        let name = format!("qkv_rope_{}", suffix(qkv.dtype())?);
        let ins = [(qkv, contiguous(ql, "qkv")?), (b, contiguous(bl, "bias")?), (cs, contiguous(cl, "cos/sin")?)];
        let consts = [d.b as u32, d.l as u32, d.nh as u32, d.nkv as u32, d.hd as u32];
        launch(dev, &name, &ins, &out, &consts, n / 2)?;
        Ok((MetalStorage::new(out, dev.clone(), n, DType::F32), Shape::from((n,))))
    }
}

/// Ordinary bias + RoPE + head split; ThinkBf16 skips bias and rounds q/k at store. Returns f32 `[q | k | v]`
/// and its views `q [B, NH, L, HD]`,
/// `k, v [B, NKV, L, HD]`.
pub(crate) fn qkv_rope(
    qkv: &Tensor,
    bias: Option<&Tensor>,
    cos_sin: &Tensor,
    d: HeadDims,
    numerics: LlamaNumerics,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    check_numerics(numerics, qkv, bias)?;
    let flat = qkv.apply_op3_no_bwd(bias.unwrap_or(qkv), cos_sin, &QkvRope { d, numerics, hl: 0, flags: 0 })?;
    let (nq, nk) = (d.b * d.nh * d.l * d.hd, d.b * d.nkv * d.l * d.hd);
    let q = flat.narrow(0, 0, nq)?.reshape((d.b, d.nh, d.l, d.hd))?;
    let k = flat.narrow(0, nq, nk)?.reshape((d.b, d.nkv, d.l, d.hd))?;
    let v = flat.narrow(0, nq + nk, nk)?.reshape((d.b, d.nkv, d.l, d.hd))?;
    Ok((flat, q, k, v))
}

/// [`qkv_rope`] for the tensor-core attention (CUDA): also returns the layer's K and V split into f16 hi / lo planes,
/// `[K hi | K lo | V hi | V lo]` of `B*NKV*L*HD` each, as [`split_hilo`] of K and of V would give them. `v_lo`: write
/// the V lo plane (not read by the attention when V is exact f16); `kv_f32`: also write K and V into the flat f32
/// buffer (a prefix capture needs them; otherwise only its Q part is read).
#[cfg(feature = "cuda")]
pub(crate) fn qkv_rope_hilo(
    qkv: &Tensor,
    bias: Option<&Tensor>,
    cos_sin: &Tensor,
    d: HeadDims,
    v_lo: bool,
    kv_f32: bool,
    numerics: LlamaNumerics,
) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
    check_numerics(numerics, qkv, bias)?;
    let nk = d.b * d.nkv * d.l * d.hd;
    // SAFETY: qkv_rope writes the K hi, K lo and V hi planes, and the V lo plane when it is read (`v_lo`).
    let hl = unsafe { Tensor::empty((4 * nk,), DType::F16, qkv.device())? };
    let flags = 1 | if v_lo { 2 } else { 0 } | if kv_f32 { 0 } else { 4 };
    let flat =
        qkv.apply_op3_no_bwd(bias.unwrap_or(qkv), cos_sin, &QkvRope { d, numerics, hl: device_addr_f16(&hl)?, flags })?;
    let nq = d.b * d.nh * d.l * d.hd;
    let q = flat.narrow(0, 0, nq)?.reshape((d.b, d.nh, d.l, d.hd))?;
    let k = flat.narrow(0, nq, nk)?.reshape((d.b, d.nkv, d.l, d.hd))?;
    let v = flat.narrow(0, nq + nk, nk)?.reshape((d.b, d.nkv, d.l, d.hd))?;
    Ok((flat, q, k, v, hl))
}

#[cfg_attr(
    not(any(feature = "cuda", target_os = "macos")),
    allow(dead_code, reason = "Head dimensions and dtype are read only by the GPU implementations")
)]
struct MergeHeads(HeadDims, DType);

impl CustomOp1 for MergeHeads {
    fn name(&self) -> &'static str {
        "merge-heads"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::{cudarc::driver::PushKernelArg, WrapErr};
        let (d, dt) = (self.0, self.1);
        let n = d.b * d.l * d.nh * d.hd;
        let dev = x.device.clone();
        let xv = view!(x, f32, contiguous(xl, "attention output")?);
        let st = by_dtype!(dt, |T, S| {
            // SAFETY: every element is written by the kernel.
            let out = unsafe { dev.alloc::<T>(n)? };
            let f = cu::func(&dev, &format!("merge_heads_{S}"), "basal_fused", cu::ptx)?;
            let mut a = f.builder();
            let c = [d.b as u32, d.l as u32, d.nh as u32, d.hd as u32];
            a.arg(&xv).arg(&out).arg(&c[0]).arg(&c[1]).arg(&c[2]).arg(&c[3]);
            // SAFETY: argument types and counts match the kernel signature.
            unsafe { a.launch(cu::cfg(n)) }.w()?;
            <T as candle_core::cuda_backend::CudaDType>::wrap_cuda_slice(out, dev.clone())
        });
        Ok((st, Shape::from((d.b * d.l, d.nh * d.hd))))
    }
    #[cfg(target_os = "macos")]
    fn metal_fwd(&self, x: &MetalStorage, xl: &Layout) -> Result<(MetalStorage, Shape)> {
        let (d, dt) = (self.0, self.1);
        if x.dtype() != DType::F32 {
            candle_core::bail!("merge_heads: input must be f32");
        }
        let n = d.b * d.l * d.nh * d.hd;
        let dev = x.device();
        let out = dev.new_buffer_builder().with_size_for(n, dt).with_label("merge_heads").build()?;
        let name = format!("merge_heads_{}", suffix(dt)?);
        let consts = [d.b as u32, d.l as u32, d.nh as u32, d.hd as u32];
        launch(dev, &name, &[(x, contiguous(xl, "attention output")?)], &out, &consts, n)?;
        Ok((MetalStorage::new(out, dev.clone(), n, dt), Shape::from((d.b * d.l, d.nh * d.hd))))
    }
}

/// f32 `[B, NH, L, HD]` -> `[B*L, NH*HD]` in `dt`.
pub fn merge_heads(x: &Tensor, d: HeadDims, dt: DType) -> Result<Tensor> {
    x.apply_op1_no_bwd(&MergeHeads(d, dt))
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "Softmax dimensions are used only by the CUDA kernel"))]
struct MaskedSoftmax {
    l: usize,
    scale: f32,
}

impl CustomOp2 for MaskedSoftmax {
    fn name(&self) -> &'static str {
        "masked-softmax"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, s: &CudaStorage, sl: &Layout, m: &CudaStorage, ml: &Layout) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        if s.dtype() != DType::F32 || m.dtype() != DType::F32 {
            candle_core::bail!("masked_softmax: f32 only");
        }
        let lk = sl.shape().dims().last().copied().unwrap_or(0);
        let n = sl.shape().elem_count();
        let rows = n / lk.max(1);
        if ml.shape().elem_count() != self.l * lk || !rows.is_multiple_of(self.l) {
            candle_core::bail!("masked_softmax: mask {:?} does not match scores {:?}", ml.shape(), sl.shape());
        }
        let dev = s.device.clone();
        let (sv, mv) = (view!(s, f32, contiguous(sl, "scores")?), view!(m, f32, contiguous(ml, "mask")?));
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<f32>(n)? };
        let f = cu::func(&dev, "masked_softmax_f32", "basal_fused", cu::ptx)?;
        let mut a = f.builder();
        let (l_, lk_) = (self.l as u32, lk as u32);
        a.arg(&sv).arg(&mv).arg(&out).arg(&l_).arg(&lk_).arg(&self.scale);
        let threads = if lk >= 1024 { 256 } else { 128 };
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: argument types and counts match the kernel signature.
        unsafe { a.launch(cfg) }.w()?;
        Ok((CudaStorage { slice: Cs::F32(out), device: dev }, sl.shape().clone()))
    }
}

/// `softmax(scores * scale + mask)` over the last dimension (CUDA, f32): `scores [.., R, LK]` whose rows are query
/// positions `0..l` repeated per head, `mask [l, LK]` shared by all heads.
pub fn masked_softmax(scores: &Tensor, mask: &Tensor, l: usize, scale: f32) -> Result<Tensor> {
    scores.apply_op2_no_bwd(mask, &MaskedSoftmax { l, scale })
}

#[cfg(feature = "cuda")]
struct GemmaAudioAttention<'a> {
    relative: &'a Tensor,
    valid: &'a Tensor,
}

#[cfg(feature = "cuda")]
impl CustomOp3 for GemmaAudioAttention<'_> {
    fn name(&self) -> &'static str {
        "gemma-audio-attention-f32"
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
        no_cpu()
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
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;

        let (rs, rl) = self.relative.storage_and_layout();
        let (vs, valid_layout) = self.valid.storage_and_layout();
        let (candle_core::Storage::Cuda(relative), candle_core::Storage::Cuda(valid)) = (&*rs, &*vs) else {
            candle_core::bail!("Gemma audio attention requires CUDA operands");
        };
        let n = ql.shape().dims()[0]; // Validated by gemma_audio_attention before dispatch.
        let q = view!(q, f32, contiguous(ql, "audio query")?);
        let k = view!(k, f32, contiguous(kl, "audio key")?);
        let v = view!(v, f32, contiguous(vl, "audio value")?);
        let r = view!(relative, f32, contiguous(rl, "audio relative positions")?);
        let valid = view!(valid, u32, contiguous(valid_layout, "audio validity")?);
        let dev = relative.device.clone();
        // SAFETY: validated n is 1..=751. Every one of n*8 complete warps writes its 128
        // output features exactly once, four per lane, before any subsequent operation reads them.
        let out = unsafe { dev.alloc::<f32>(n * 8 * 128)? };
        let f = cu::func(&dev, "gemma_audio_attention_f32", "basal_fused", cu::ptx)?;
        let mut a = f.builder();
        let frames = n as u32;
        a.arg(&q).arg(&k).arg(&v).arg(&r).arg(&valid).arg(&out).arg(&frames);
        let cfg =
            LaunchConfig { grid_dim: ((frames * 8).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: the wrapper validates contiguous FP32 [n,8,128] Q/K/V, [13,8,128]
        // relative positions and n u32 validity flags on one device. Indexes stay in these
        // allocations. Each warp owns its shared-memory row and synchronizes it with syncwarp.
        // Borrowed storage and driver pointer guards remain alive through enqueue on the same
        // stream; the output has owned storage and Cudarc tracks outstanding stream accesses.
        unsafe { a.launch(cfg) }.w()?;
        Ok((CudaStorage { slice: Cs::F32(out), device: dev }, Shape::from((n, 8, 128))))
    }
}

/// FP32 Conformer attention with 11 past frames, relative position 12-lag and a softcap of 50.
/// Its reduction tree differs from cuBLAS; validate model quality against upstream FP32.
#[cfg(feature = "cuda")]
pub(crate) fn gemma_audio_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    relative: &Tensor,
    valid: &Tensor,
) -> Result<Tensor> {
    let (n, heads, width) = q.dims3()?;
    if !(1..=751).contains(&n)
        || heads != 8
        || width != 128
        || k.dims() != q.dims()
        || v.dims() != q.dims()
        || relative.dims() != [13, 8, 128]
        || valid.dims() != [n]
        || [q, k, v, relative].iter().any(|t| t.dtype() != DType::F32)
        || valid.dtype() != DType::U32
        || [k, v, relative, valid].iter().any(|t| !q.device().same_device(t.device()))
    {
        candle_core::bail!("invalid Gemma audio attention operands");
    }
    q.apply_op3_no_bwd(k, v, &GemmaAudioAttention { relative, valid })
}

/// Device address of the first element of a contiguous f32 CUDA tensor (for prefix K/V read by a kernel).
#[cfg(feature = "cuda")]
pub fn device_addr_f32(t: &Tensor) -> Result<u64> {
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    let (st, l) = t.storage_and_layout();
    let candle_core::Storage::Cuda(cs) = &*st else { candle_core::bail!("device_addr_f32: not a CUDA tensor") };
    let start = contiguous(l, "prefix K/V")?;
    let slice = <f32 as candle_core::cuda_backend::CudaDType>::as_cuda_slice(cs)?;
    let stream = cs.device.cuda_stream();
    let (p, _g) = slice.device_ptr(&stream);
    Ok(p + (start * 4) as u64)
}

#[cfg(feature = "cuda")]
struct LetterLogits;

#[cfg(feature = "cuda")]
impl CustomOp3 for LetterLogits {
    fn name(&self) -> &'static str {
        "letter-logits"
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
        no_cpu()
    }
    fn cuda_fwd(
        &self,
        h: &CudaStorage,
        hl: &Layout,
        w: &CudaStorage,
        wl: &Layout,
        ids: &CudaStorage,
        il: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::PushKernelArg;
        use candle_core::cuda_backend::WrapErr;
        let (r, hd) = hl.shape().dims2()?;
        let (_, hd2) = wl.shape().dims2()?;
        let u = il.shape().elem_count();
        if hd != hd2 || w.dtype() != DType::BF16 || ids.dtype() != DType::U32 {
            candle_core::bail!("letter_logits: hidden [R, H], bf16 lm_head [V, H], u32 ids expected");
        }
        let dev = h.device.clone();
        let wv = view!(w, half::bf16, contiguous(wl, "lm_head")?);
        let iv = view!(ids, u32, contiguous(il, "ids")?);
        let ho = contiguous(hl, "hidden")?;
        // SAFETY: every element is written by the kernel.
        let out = unsafe { dev.alloc::<f32>(r * u)? };
        by_dtype!(h.dtype(), |T, S| {
            let hv = view!(h, T, ho);
            let f = cu::func(&dev, &format!("letter_logits_{S}"), "basal_fused", cu::ptx)?;
            let mut a = f.builder();
            let c = [r as u32, u as u32, hd as u32];
            a.arg(&hv).arg(&wv).arg(&iv).arg(&out).arg(&c[0]).arg(&c[1]).arg(&c[2]);
            // SAFETY: argument types and counts match the kernel signature.
            unsafe { a.launch(cu::cfg(r * u * 32)) }.w()?;
        });
        Ok((CudaStorage { slice: Cs::F32(out), device: dev }, Shape::from((r, u))))
    }
}

/// f32 logits `[R, U]` of the letter rows `ids` of the bf16 `lm_head` for the hidden states `[R, H]` (CUDA), with a
/// summation order that does not depend on R or U.
#[cfg(feature = "cuda")]
pub fn letter_logits(hidden: &Tensor, lm_head: &Tensor, ids: &Tensor) -> Result<Tensor> {
    hidden.apply_op3_no_bwd(lm_head, ids, &LetterLogits)
}

/// Ranges per unit: the depth of a packed row ([`basal_core::pack::MAX_TREE_DEPTH`]).
#[cfg(feature = "cuda")]
const TREE_MAXR: usize = 8;
/// Units per launch; the table is a kernel parameter (128 × 120 B, within the 32 KiB parameter limit of CUDA 12.1+
/// on sm_70+).
#[cfg(feature = "cuda")]
const TREE_MAXU: usize = 128;

/// One work unit of [`attention_tree`]: the queries `q_off..q_off + q_len` (one block of a packed row, compact token
/// indices) and their keys: `np` prefix keys (`pk`, `pv`: device addresses of f32 `[NKV, np, HD]`, 0 when `np == 0`)
/// followed by the token ranges `ranges` (ancestor blocks from the root down, then the own block). A two-way
/// prompt occupies one whole unit without a prefix and every query sees all its keys.
#[cfg(feature = "cuda")]
#[derive(Clone, Debug, Default)]
pub struct TreeUnit {
    pub pk: u64,
    pub pv: u64,
    /// the prefix K / V split into f16 hi / lo planes (tensor-core kernel), 0 when unused
    pub pkh: u64,
    pub pvh: u64,
    pub np: usize,
    pub q_off: usize,
    pub q_len: usize,
    pub two_way: bool,
    pub ranges: Vec<(usize, usize)>,
}

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TreeUnitC {
    pk: u64,
    pv: u64,
    pkh: u64,
    pvh: u64,
    np: u32,
    q_off: u32,
    q_len: u32,
    tile0: u32,
    nr: u32,
    two_way: u32,
    r_off: [u32; TREE_MAXR],
    r_len: [u32; TREE_MAXR],
}

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Clone, Copy)]
struct TreeTable {
    u: [TreeUnitC; TREE_MAXU],
    n: u32,
    pad: u32,
}

// SAFETY: plain-old-data passed by value as a kernel parameter.
#[cfg(feature = "cuda")]
unsafe impl candle_core::cuda_backend::cudarc::driver::DeviceRepr for TreeTable {}

#[cfg(feature = "cuda")]
struct AttentionTree<'a> {
    units: &'a [TreeUnit],
    total: usize,
    nh: usize,
    nkv: usize,
    scale: f32,
    /// tensor-core kernel (`attn_tree_tc*`, see [`tc_kernel`]) instead of the f32 SIMT kernel (attn_tree_f32)
    tc: bool,
    tc_kernel: &'static str,
    /// V values are exact f16 (f16 forward): the lo plane of V is zero and skipped
    v_exact: bool,
    /// tensor-core kernels: output merged heads `[T, NH * HD]` in this dtype (f16 / bf16) instead of f32 heads
    merged: Option<DType>,
}

/// Dynamic shared memory of attn_tree_tc_pipe: two stages of K and of V tiles (8 x 32 x 136 x 2); the other tensor-core
/// kernels take half: one Q plane of up to 128 rows, then the K / V tiles (4 x 32 x 136 x 2) in the same memory.
#[cfg(feature = "cuda")]
const TC_SMEM: usize = 8 * 32 * 136 * 2;

#[cfg(feature = "cuda")]
impl CustomOp3 for AttentionTree<'_> {
    fn name(&self) -> &'static str {
        "attention-tree"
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
        no_cpu()
    }
    /// `khl`, `vhl`: the layer's K and V split into f16 hi / lo planes (tensor-core kernel; ignored by the f32 one).
    fn cuda_fwd(
        &self,
        qkv: &CudaStorage,
        ql: &Layout,
        khl: &CudaStorage,
        kl: &Layout,
        vhl: &CudaStorage,
        vl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        const HD: usize = 128;
        let (t, nh, nkv) = (self.total, self.nh, self.nkv);
        if qkv.dtype() != DType::F32 || ql.shape().elem_count() != (nh + 2 * nkv) * t * HD {
            candle_core::bail!("attention_tree: expects the f32 qkv_rope output with head_dim {HD}");
        }
        let dev = qkv.device.clone();
        let qv = view!(qkv, f32, contiguous(ql, "qkv")?);
        let n = nh * t * HD;
        let out = match self.merged {
            // SAFETY: every query of every unit is written; the units cover the token list.
            None => Cs::F32(unsafe { dev.alloc::<f32>(n)? }),
            // SAFETY: as above.
            Some(DType::F16) => Cs::F16(unsafe { dev.alloc::<half::f16>(n)? }),
            // SAFETY: as above.
            Some(DType::BF16) => Cs::BF16(unsafe { dev.alloc::<half::bf16>(n)? }),
            Some(d) => candle_core::bail!("attention_tree: merged output in {d:?}"),
        };
        let out_mode: u32 = match self.merged {
            None => 0,
            Some(DType::F16) => 1,
            _ => 2,
        };
        // Hopper: blocks of 64 query rows (attn_tree_wgp64, one warpgroup) instead of 128 when twice the blocks still
        // fit on the SMs at once (short prompts), more blocks then share the work; a row computes the same either way
        let rep = nh / nkv;
        let kernel = match self.tc_kernel {
            // These explicit specializations assume exact f16 V and merged f16 output. Other dtypes
            // keep the corresponding parent's arithmetic and runtime dtype handling.
            "attn_tree_tc_static" if !self.v_exact || self.merged != Some(DType::F16) => "attn_tree_tc",
            "attn_tree_tc_qk1_static" if !self.v_exact || self.merged != Some(DType::F16) => "attn_tree_tc_qk1",
            "attn_tree_tc_f16_static" if !self.v_exact || self.merged != Some(DType::F16) => "attn_tree_tc_f16",
            "attn_tree_wgp" if crate::plan::DiagnosticOverrides::process().att() != Some("wgp") => {
                let blocks128: usize = self.units.iter().map(|s| (rep * s.q_len).div_ceil(128)).sum::<usize>() * nkv;
                if 2 * blocks128 <= cu::sm_count(&dev)? as usize {
                    "attn_tree_wgp64"
                } else {
                    "attn_tree_wgp"
                }
            }
            k => k,
        };
        // rows per block and threads: attn_tree_tc* TC_BM / TC_THREADS, attn_tree_f32 ATT_BM / ATT_THREADS
        let (name, bm, threads, smem) = match kernel {
            _ if !self.tc => ("attn_tree_f32", 16, 128, 0),
            k @ "attn_tree_tc_pipe" => (k, 128, 256, TC_SMEM),
            // Four warps cover 64 rows; XOR layouts fit in 32 KiB without row padding.
            k @ "attn_tree_tc64" => (k, 64, 128, TC_SMEM / 2),
            k @ "attn_tree_tc_sw128" => (k, 128, 256, 4 * 32 * 128 * 2),
            k @ "attn_tree_tc64_sw128" => (k, 64, 128, 4 * 32 * 128 * 2),
            // Q hi / lo of 128 rows, then the K / V tiles
            k @ "attn_tree_wg" => (k, 128, 256, (2 * 128 * 128 + 4 * 32 * 128) * 2),
            // Q hi / lo, then two stages of K hi / lo and V hi
            k @ "attn_tree_wgp" => (k, 128, 256, (2 * 128 * 128 + 2 * 3 * 32 * 128) * 2),
            // one warpgroup: 64 query rows
            k @ "attn_tree_wgp64" => (k, 64, 128, (2 * 64 * 128 + 2 * 3 * 32 * 128) * 2),
            k => (k, 128, 256, TC_SMEM / 2),
        };
        // SW128 reduces shared-memory conflicts in the measured Hopper f16 WGP path. Keep the original layout
        // and the copy-only experiment available for A/B; shape selection and arithmetic stay identical.
        static LOAD: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let load = *LOAD.get_or_init(|| match crate::plan::DiagnosticOverrides::process().wgp_load() {
            Some("original") => 0,
            Some("coalesced") => 1,
            _ => 2,
        });
        let name = match (name, load) {
            ("attn_tree_wgp", 1) => "attn_tree_wgp_coalesced",
            ("attn_tree_wgp64", 1) => "attn_tree_wgp64_coalesced",
            ("attn_tree_wgp", 2) => "attn_tree_wgp_sw128",
            ("attn_tree_wgp64", 2) => "attn_tree_wgp64_sw128",
            (name, _) => name,
        };
        let f = match (name, cu::ptx_90a(&dev)?) {
            (name, Some(ptx)) if name.starts_with("attn_tree_wg") => {
                cu::func(&dev, name, "basal_fused_90a", |_| Ok(ptx))?
            }
            (name, None) if name.starts_with("attn_tree_wg") => {
                candle_core::bail!("BASAL_ATT={name} needs a Hopper GPU (compute capability 9.0)")
            }
            _ => cu::func(&dev, name, "basal_fused", cu::ptx)?,
        };
        if smem > 0 && f.fresh {
            use candle_core::cuda_backend::cudarc::driver::sys::CUfunction_attribute;
            f.set_attribute(CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32).w()?;
            if name.starts_with("attn_tree_wg") {
                // the largest shared memory carveout: two blocks of 96 KiB per SM
                f.set_attribute(CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100).w()?;
            }
        }
        for chunk in self.units.chunks(TREE_MAXU) {
            let mut tab = TreeTable { u: [TreeUnitC::default(); TREE_MAXU], n: chunk.len() as u32, pad: 0 };
            let mut tiles = 0u32;
            for (d, s) in tab.u.iter_mut().zip(chunk) {
                if s.ranges.is_empty() || s.ranges.len() > TREE_MAXR || s.ranges.last().unwrap().0 != s.q_off {
                    candle_core::bail!("attention_tree: unit needs 1..={TREE_MAXR} ranges ending with its own block");
                }
                if self.tc && s.np > 0 && (s.pkh == 0 || s.pvh == 0) {
                    candle_core::bail!("attention_tree: the tensor-core kernel needs split prefix K/V");
                }
                let mut c = TreeUnitC {
                    pk: s.pk,
                    pv: s.pv,
                    pkh: s.pkh,
                    pvh: s.pvh,
                    np: s.np as u32,
                    q_off: s.q_off as u32,
                    q_len: s.q_len as u32,
                    tile0: tiles,
                    nr: s.ranges.len() as u32,
                    two_way: u32::from(s.two_way),
                    ..Default::default()
                };
                for (i, &(o, l)) in s.ranges.iter().enumerate() {
                    c.r_off[i] = o as u32;
                    c.r_len[i] = l as u32;
                }
                *d = c;
                tiles += (rep * s.q_len).div_ceil(bm) as u32;
            }
            let mut a = f.builder();
            let (t_, nh_, nkv_, vx) = (t as u32, nh as u32, nkv as u32, u32::from(self.v_exact));
            if self.tc {
                let (kv, vv) = (
                    view!(khl, half::f16, contiguous(kl, "K hi/lo")?),
                    view!(vhl, half::f16, contiguous(vl, "V hi/lo")?),
                );
                a.arg(&qv).arg(&kv).arg(&vv);
                match &out {
                    Cs::F32(o) => a.arg(o),
                    Cs::F16(o) => a.arg(o),
                    Cs::BF16(o) => a.arg(o),
                    _ => unreachable!("allocated above"),
                };
                a.arg(&tab).arg(&t_).arg(&nh_).arg(&nkv_).arg(&self.scale).arg(&vx);
                if self.tc_kernel != "attn_tree_tc_pipe" {
                    a.arg(&out_mode);
                }
                // SAFETY: argument types and counts match the kernel signature; prefix addresses are live tensors.
                unsafe {
                    a.launch(LaunchConfig {
                        grid_dim: (tiles, nkv as u32, 1),
                        block_dim: (threads, 1, 1),
                        shared_mem_bytes: smem as u32,
                    })
                }
                .w()?;
                continue;
            }
            let Cs::F32(out) = &out else { candle_core::bail!("attention_tree: the f32 kernel has f32 output") };
            a.arg(&qv).arg(out).arg(&tab).arg(&t_).arg(&nh_).arg(&nkv_).arg(&self.scale);
            let cfg = LaunchConfig {
                grid_dim: (tiles, nkv as u32, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: smem as u32,
            };
            // SAFETY: argument types and counts match the kernel signature; prefix addresses are live tensors.
            unsafe { a.launch(cfg) }.w()?;
        }
        let shape = if self.merged.is_some() { Shape::from((t, nh * HD)) } else { Shape::from((1, nh, t, HD)) };
        Ok((CudaStorage { slice: out, device: dev }, shape))
    }
}

/// Tensor-core attention kernel: `tc` (Q·K with f16 hi/lo operands, three MMAs, and P split into hi/lo for P·V:
/// products close to f32), on compute capability 9.0 the same with Hopper warpgroup MMAs and the next K / V tile
/// loading during the current one (`wgp`; `wg` without that overlap; both bitwise the same outputs on H100);
/// `BASAL_ATT` selects one for A/B: `tc`, `wg`, `wgp`, `tc-pv1` (P rounded to f16), `tc-qk1` (Q·K from the f16 hi
/// parts only), `tc-f16` (both), `tc-pipe`. `tc64`, `tc-sw128` and `tc64-sw128` are opt-in layout/block-size
/// candidates with the arithmetic of `tc`; their runtime parity and speed must be measured before promotion.
/// `tc-static`, `tc-qk1-static` and `tc-f16-static` specialize their parent's exact-f16 V/output handling;
/// other V/output dtypes retain the parent kernel. The per-backend inference policy may override this selector.
/// Softmax and accumulation stay f32; supported kernels write merged f16/bf16 output when requested. Without
/// `BASAL_ATT`, `default`: the kernel the frozen plan's device rule fixed for the stage's GPU
/// (`plan::DeviceDefaultRule`).
#[cfg(feature = "cuda")]
pub fn tc_kernel(default: &'static str) -> &'static str {
    static K: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    let forced = *K.get_or_init(|| match crate::plan::DiagnosticOverrides::process().att() {
        Some("tc") => Some("attn_tree_tc"),
        Some("tc-static") => Some("attn_tree_tc_static"),
        Some("tc-qk1-static") => Some("attn_tree_tc_qk1_static"),
        Some("tc-f16-static") => Some("attn_tree_tc_f16_static"),
        Some("tc64") => Some("attn_tree_tc64"),
        Some("tc-sw128") => Some("attn_tree_tc_sw128"),
        Some("tc64-sw128") => Some("attn_tree_tc64_sw128"),
        Some("tc-pv1") => Some("attn_tree_tc_pv1"),
        Some("tc-qk1") => Some("attn_tree_tc_qk1"),
        Some("tc-f16") => Some("attn_tree_tc_f16"),
        Some("tc-pipe") => Some("attn_tree_tc_pipe"),
        Some("wg") => Some("attn_tree_wg"),
        Some("wgp") => Some("attn_tree_wgp"),
        Some("wgp64") => Some("attn_tree_wgp64"),
        _ => None,
    });
    forced.unwrap_or(default)
}

/// f32 attention of all units (blocks of packed rows) of a forward (CUDA), invariant to how questions are packed:
/// `qkv` = the flat [`qkv_rope`] output over `d.l` tokens. Returns `[1, NH, total, HD]`.
/// `tc = Some((khl, vhl, v_exact))`: tensor cores with f16 hi/lo operands (about f32 accuracy) on the layer's K / V
/// split by [`split_hilo`]; `None`: the f32 SIMT kernel.
#[cfg(feature = "cuda")]
pub fn attention_tree(
    qkv: &Tensor,
    units: &[TreeUnit],
    d: HeadDims,
    scale: f32,
    tc: Option<(&Tensor, &Tensor, bool)>,
    merge: Option<DType>,
    kernel: &'static str,
) -> Result<Tensor> {
    if !qkv.device().is_cuda() {
        candle_core::bail!("attention_tree: qkv must be on a CUDA device");
    }
    // the tensor-core kernels (except tc-pipe) write merged heads themselves, bitwise as merge_heads would
    let in_kernel =
        merge.filter(|&dt| tc.is_some() && kernel != "attn_tree_tc_pipe" && matches!(dt, DType::F16 | DType::BF16));
    let att = crate::plan::DiagnosticOverrides::process().att();
    let op = AttentionTree {
        units,
        total: d.l,
        nh: d.nh,
        nkv: d.nkv,
        scale,
        tc: tc.is_some(),
        // the Hopper kernels are measured for f16 forwards: a bf16 forward (V lo plane) keeps tc unless BASAL_ATT asks
        // for wg / wgp; wgp has no V lo stage, so wg runs instead
        tc_kernel: match (kernel, tc.is_some_and(|t| t.2), matches!(att, Some("wg" | "wgp" | "wgp64"))) {
            ("attn_tree_wg" | "attn_tree_wgp" | "attn_tree_wgp64", false, false) => "attn_tree_tc",
            ("attn_tree_wgp" | "attn_tree_wgp64", false, true) => "attn_tree_wg",
            (k, _, _) => k,
        },
        v_exact: tc.is_some_and(|t| t.2),
        merged: in_kernel,
    };
    let o = match tc {
        Some((k, v, _)) => qkv.apply_op3_no_bwd(k, v, &op)?,
        None => qkv.apply_op3_no_bwd(qkv, qkv, &op)?,
    };
    match merge {
        Some(dt) if in_kernel.is_none() => merge_heads(&o, d, dt),
        _ => Ok(o),
    }
}

/// One work unit of [`attention_tree_metal`]: the queries `q_off..q_off + q_len` (one block of a packed row, compact
/// token indices) and their keys: the precomputed prefix `past` (an index into the `pasts` of the call) followed by
/// the token ranges `ranges` (ancestor blocks from the root down, then the own block). A two-way unit is
/// a whole prompt without a prefix.
#[cfg(target_os = "macos")]
#[derive(Clone, Debug)]
pub struct MetalTreeUnit {
    pub past: Option<usize>,
    pub q_off: usize,
    pub q_len: usize,
    pub two_way: bool,
    pub ranges: Vec<(usize, usize)>,
}

/// `TreeUnit` of kernels.metal.
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MetalTreeUnitC {
    np: u32,
    q_off: u32,
    q_len: u32,
    tile0: u32,
    nr: u32,
    two_way: u32,
    pad: [u32; 2],
    r_off: [u32; 8],
    r_len: [u32; 8],
}

#[cfg(target_os = "macos")]
struct AttentionTreeMetal<'a> {
    units: &'a [MetalTreeUnit],
    /// prefix K / V of the layer, f32 `[1, NKV, np, HD]`
    pasts: &'a [(&'a Tensor, &'a Tensor)],
    total: usize,
    nh: usize,
    nkv: usize,
    scale: f32,
}

#[cfg(target_os = "macos")]
impl CustomOp1 for AttentionTreeMetal<'_> {
    fn name(&self) -> &'static str {
        "attention-tree"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    fn metal_fwd(&self, qkv: &MetalStorage, ql: &Layout) -> Result<(MetalStorage, Shape)> {
        use objc2_metal::MTLSize;
        const HD: usize = 128;
        /// Units per dispatch: the table goes through setBytes (at most 4 KiB).
        const MAXU: usize = 32;
        let (t, nh, nkv) = (self.total, self.nh, self.nkv);
        if qkv.dtype() != DType::F32 || ql.shape().elem_count() != (nh + 2 * nkv) * t * HD {
            candle_core::bail!("attention_tree: expects the f32 qkv_rope output with head_dim {HD}");
        }
        let dev = qkv.device();
        let n = nh * t * HD;
        let out = dev.new_buffer_builder().with_size_for(n, DType::F32).with_label("attention_tree").build()?;
        let p = metal::pipeline(dev, "attn_tree_f32")?;
        let qo = contiguous(ql, "qkv")? * 4;
        let rep = nh / nkv;
        // simdgroups (8 query rows each) per threadgroup, at most ATT_SG = 8; the result does not depend on it
        let nsg: usize =
            crate::plan::DiagnosticOverrides::process().att_sg().and_then(|v| v.parse().ok()).unwrap_or(8).clamp(1, 8);
        // one dispatch per prefix (it is bound as a buffer) and per MAXU units
        let mut groups: Vec<(Option<usize>, Vec<&MetalTreeUnit>)> = Vec::new();
        for u in self.units {
            match groups.iter_mut().find(|g| g.0 == u.past) {
                Some(g) => g.1.push(u),
                None => groups.push((u.past, vec![u])),
            }
        }
        for (past, us) in &groups {
            let guards = match past {
                Some(i) => {
                    let (k, v) = self.pasts[*i];
                    Some((k.storage_and_layout(), v.storage_and_layout(), k.dim(2)?))
                }
                None => None,
            };
            let (pk, pv, np) = match &guards {
                Some(((ks, kl), (vs, vl), np)) => {
                    let (candle_core::Storage::Metal(k), candle_core::Storage::Metal(v)) = (&**ks, &**vs) else {
                        candle_core::bail!("attention_tree: prefix K/V not on Metal")
                    };
                    if k.dtype() != DType::F32 || v.dtype() != DType::F32 {
                        candle_core::bail!("attention_tree: prefix K/V must be f32");
                    }
                    ((k.buffer(), contiguous(kl, "prefix K")? * 4), (v.buffer(), contiguous(vl, "prefix V")? * 4), *np)
                }
                None => ((qkv.buffer(), qo), (qkv.buffer(), qo), 0),
            };
            for chunk in us.chunks(MAXU) {
                let mut tab = Vec::with_capacity(chunk.len());
                let mut tiles = 0u32;
                for u in chunk {
                    if u.ranges.is_empty() || u.ranges.len() > 8 || u.ranges.last().unwrap().0 != u.q_off {
                        candle_core::bail!("attention_tree: unit needs 1..=8 ranges ending with its own block");
                    }
                    let mut c = MetalTreeUnitC {
                        np: np as u32,
                        q_off: u.q_off as u32,
                        q_len: u.q_len as u32,
                        tile0: tiles,
                        nr: u.ranges.len() as u32,
                        two_way: u32::from(u.two_way),
                        ..Default::default()
                    };
                    for (i, &(o, l)) in u.ranges.iter().enumerate() {
                        c.r_off[i] = o as u32;
                        c.r_len[i] = l as u32;
                    }
                    tab.push(c);
                    tiles += (rep * u.q_len).div_ceil(8 * nsg) as u32;
                }
                let guard = dev.command_encoder()?;
                let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = guard.as_ref();
                enc.set_compute_pipeline_state(&p);
                enc.set_input_buffer(0, Some(qkv.buffer()), qo);
                enc.set_input_buffer(1, Some(pk.0), pk.1);
                enc.set_input_buffer(2, Some(pv.0), pv.1);
                enc.set_output_buffer(3, Some(&out), 0);
                enc.set_bytes_directly(4, std::mem::size_of_val(tab.as_slice()), tab.as_ptr().cast());
                let c = [tab.len() as u32, t as u32, nh as u32, nkv as u32];
                for (i, x) in c.iter().enumerate() {
                    enc.set_bytes(5 + i, x);
                }
                enc.set_bytes(9, &self.scale);
                enc.dispatch_thread_groups(
                    MTLSize { width: tiles as usize, height: nkv, depth: 1 },
                    MTLSize { width: 32 * nsg, height: 1, depth: 1 },
                );
            }
        }
        Ok((MetalStorage::new(out, dev.clone(), n, DType::F32), Shape::from((1, nh, t, HD))))
    }
}

/// f32 attention of all units (blocks of packed rows) of a forward (Metal), invariant to how questions are packed:
/// `qkv` = the flat [`qkv_rope`] output over `d.l` tokens, `pasts` = the prefix K / V the units refer to. Returns
/// `[1, NH, total, HD]`.
#[cfg(target_os = "macos")]
pub fn attention_tree_metal(
    qkv: &Tensor,
    units: &[MetalTreeUnit],
    pasts: &[(&Tensor, &Tensor)],
    d: HeadDims,
    scale: f32,
) -> Result<Tensor> {
    qkv.apply_op1_no_bwd(&AttentionTreeMetal { units, pasts, total: d.l, nh: d.nh, nkv: d.nkv, scale })
}

#[cfg(feature = "cuda")]
struct SplitHiLo;

#[cfg(feature = "cuda")]
impl CustomOp1 for SplitHiLo {
    fn name(&self) -> &'static str {
        "split-hilo"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::PushKernelArg;
        use candle_core::cuda_backend::WrapErr;
        if x.dtype() != DType::F32 {
            candle_core::bail!("split_hilo: f32 input expected");
        }
        let n = xl.shape().elem_count();
        let dev = x.device.clone();
        let xv = view!(x, f32, contiguous(xl, "x")?);
        // SAFETY: both planes are written by the kernel.
        let out = unsafe { dev.alloc::<half::f16>(2 * n)? };
        let f = cu::func(&dev, "split_hilo_f32", "basal_fused", cu::ptx)?;
        let mut a = f.builder();
        let n64 = n as u64;
        a.arg(&xv).arg(&out).arg(&n64);
        // SAFETY: argument types and counts match the kernel signature.
        unsafe { a.launch(cu::cfg(n)) }.w()?;
        Ok((CudaStorage { slice: Cs::F16(out), device: dev }, Shape::from((2 * n,))))
    }
}

/// f32 `x` (contiguous, n elements) -> f16 `[hi: n | lo: n]` with hi = f16(x), lo = f16(x - hi) (CUDA).
#[cfg(feature = "cuda")]
pub fn split_hilo(x: &Tensor) -> Result<Tensor> {
    x.apply_op1_no_bwd(&SplitHiLo)
}

/// Device address of the first element of a contiguous f16 CUDA tensor.
#[cfg(feature = "cuda")]
pub fn device_addr_f16(t: &Tensor) -> Result<u64> {
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    let (st, l) = t.storage_and_layout();
    let candle_core::Storage::Cuda(cs) = &*st else { candle_core::bail!("device_addr_f16: not a CUDA tensor") };
    let start = contiguous(l, "split prefix K/V")?;
    let slice = <half::f16 as candle_core::cuda_backend::CudaDType>::as_cuda_slice(cs)?;
    let stream = cs.device.cuda_stream();
    let (p, _g) = slice.device_ptr(&stream);
    Ok(p + (start * 2) as u64)
}

/// Absolute positions for Gemma causal/sliding/image-group masking, evaluated on the GPU.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub(crate) struct GemmaMask {
    pub query_start: usize,
    pub key_start: usize,
    pub window: usize,
    pub use_groups: bool,
}

#[cfg(feature = "cuda")]
struct GemmaMaskedSoftmax(GemmaMask, DType);

#[cfg(feature = "cuda")]
impl CustomOp2 for GemmaMaskedSoftmax {
    fn name(&self) -> &'static str {
        "gemma-masked-softmax-f32"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }
    fn cuda_fwd(
        &self,
        scores: &CudaStorage,
        sl: &Layout,
        groups: &CudaStorage,
        gl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        let [heads, queries, keys] = sl.shape().dims() else {
            candle_core::bail!("Gemma softmax score rank");
        };
        let rows = heads * queries;
        let n = sl.shape().elem_count();
        let sv = view!(scores, f32, contiguous(sl, "Gemma scores")?);
        let gv = view!(groups, u32, contiguous(gl, "Gemma image groups")?);
        let dev = scores.device.clone();
        let storage = by_dtype!(self.1, |T, S| {
            // SAFETY: validated nonzero score dimensions fit u32. One block owns each row;
            // its strided loops write every one of the row's key columns exactly once.
            let out = unsafe { dev.alloc::<T>(n)? };
            let name = if self.1 == DType::F32 {
                "gemma_masked_softmax_f32".to_owned()
            } else {
                format!("qwen35_masked_softmax_{S}")
            };
            let f = cu::func(&dev, &name, "basal_fused", cu::ptx)?;
            let mut a = f.builder();
            let args = [
                *queries as u32,
                *keys as u32,
                self.0.query_start as u32,
                self.0.key_start as u32,
                self.0.window as u32,
                u32::from(self.0.use_groups),
            ];
            a.arg(&sv).arg(&gv).arg(&out);
            for arg in &args {
                a.arg(arg);
            }
            let threads = if *keys >= 1024 { 256 } else { 128 };
            let config =
                LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
            // SAFETY: the wrapper validates contiguous FP32 scores, U32 groups on the same device,
            // all absolute group indexes and the launch dimensions. Without image groups the kernel
            // never reads the one-element sentinel. Blocks own disjoint rows and synchronize their
            // reduction storage. Borrowed views and driver guards remain alive through enqueue;
            // owned output and Cudarc's stream tracking preserve storage lifetimes after return.
            unsafe { a.launch(config) }.w()?;
            <T as candle_core::cuda_backend::CudaDType>::wrap_cuda_slice(out, dev.clone())
        });
        Ok((storage, sl.shape().clone()))
    }
}

/// FP32 softmax with Gemma's positional mask; no dense CPU mask or per-layer mask upload.
/// The reduction tree differs from Candle's standalone softmax; compare with upstream FP32.
#[cfg(feature = "cuda")]
pub(crate) fn gemma_masked_softmax(scores: &Tensor, groups: &Tensor, mask: GemmaMask) -> Result<Tensor> {
    positional_masked_softmax(scores, groups, mask, DType::F32)
}

/// The same FP32 softmax followed by one storage-type rounding, without a separate FP32 probability tensor.
#[cfg(feature = "cuda")]
pub(crate) fn qwen35_masked_softmax(scores: &Tensor, groups: &Tensor, mask: GemmaMask, dtype: DType) -> Result<Tensor> {
    if !matches!(dtype, DType::F16 | DType::BF16 | DType::F32) {
        candle_core::bail!("Qwen3.5 softmax requires a floating output dtype");
    }
    positional_masked_softmax(scores, groups, mask, dtype)
}

#[cfg(feature = "cuda")]
pub(crate) fn positional_masked_softmax(
    scores: &Tensor,
    groups: &Tensor,
    mask: GemmaMask,
    dtype: DType,
) -> Result<Tensor> {
    let (heads, queries, keys) = scores.dims3()?;
    let group_len = groups.dims1()?;
    let query_end = mask.query_start.checked_add(queries);
    let key_end = mask.key_start.checked_add(keys);
    let rows = heads.checked_mul(queries);
    if scores.dtype() != DType::F32
        || groups.dtype() != DType::U32
        || !scores.device().same_device(groups.device())
        || heads == 0
        || queries == 0
        || keys == 0
        || group_len == 0
        || [query_end, key_end, rows, Some(mask.window), Some(queries), Some(keys)]
            .into_iter()
            .any(|n| n.is_none_or(|n| n > u32::MAX as usize))
        || (mask.use_groups && (query_end.is_none_or(|n| n > group_len) || key_end.is_none_or(|n| n > group_len)))
    {
        candle_core::bail!("invalid Gemma masked-softmax dimensions, groups or positions");
    }
    scores.apply_op2_no_bwd(groups, &GemmaMaskedSoftmax(mask, dtype))
}

/// One F32 softmax per row of [2 KV heads, queries * 4, keys].
pub(crate) struct MiniSoftmax(pub Option<usize>);

impl CustomOp1 for MiniSoftmax {
    fn name(&self) -> &'static str {
        "mini_softmax"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Mini softmax (window {:?}) requires Metal", self.0)
    }

    #[cfg(target_os = "macos")]
    fn metal_fwd(&self, x: &MetalStorage, xl: &Layout) -> Result<(MetalStorage, Shape)> {
        let (groups, rows, keys) = xl.shape().dims3()?;
        let limit = u32::MAX as usize;
        if !matches!(x.dtype(), DType::F32 | DType::F16)
            || groups != 2
            || !(4..=2048).contains(&rows)
            || !rows.is_multiple_of(4)
            || !(rows / 4..=limit / (groups * rows)).contains(&keys)
            || self.0.is_some_and(|w| !(1..=limit).contains(&w))
        {
            candle_core::bail!("Mini softmax: incompatible scores or window");
        }
        let dev = x.device();
        let name = format!("{}_{}", self.name(), suffix(x.dtype())?);
        metal::check_simd(dev, &name)?;
        let len = xl.shape().elem_count();
        let out = dev.new_buffer_builder().with_size_for(len, x.dtype()).with_label(self.name()).build()?;
        let params = [(rows / 4) as u32, keys as u32, self.0.unwrap_or(0) as u32];
        launch(dev, &name, &[(x, contiguous(xl, "scores")?)], &out, &params, groups * rows * 32)?;
        Ok((MetalStorage::new(out, dev.clone(), len, x.dtype()), xl.shape().clone()))
    }
}

/// Swap the token and KV group axes, preserving every FP16 bit.
#[cfg(target_os = "macos")]
pub(crate) struct MiniHeads;

#[cfg(target_os = "macos")]
impl CustomOp1 for MiniHeads {
    fn name(&self) -> &'static str {
        "mini_heads"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu()
    }

    fn metal_fwd(&self, x: &MetalStorage, xl: &Layout) -> Result<(MetalStorage, Shape)> {
        let (a, b, width) = xl.shape().dims3()?;
        let offset = contiguous(xl, "Mini heads")?;
        let len = xl.shape().elem_count();
        if x.dtype() != DType::F16
            || !offset.is_multiple_of(8)
            || (a != 2 && b != 2)
            || !matches!(width, 256 | 512 | 1024 | 2048)
            || !(1..=u32::MAX as usize).contains(&len)
        {
            candle_core::bail!("Mini heads: incompatible dtype, layout or shape");
        }
        let dev = x.device();
        let out = dev.new_buffer_builder().with_size_for(len, x.dtype()).with_label(self.name()).build()?;
        let params = [(width / 8).ilog2(), (len / 16) as u32, u32::from(a == 2)];
        launch(dev, self.name(), &[(x, offset)], &out, &params, len / 8)?;
        Ok((MetalStorage::new(out, dev.clone(), len, x.dtype()), Shape::from((b, a, width))))
    }
}
