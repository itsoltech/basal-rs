//! Device-resident Had.16.3 W4A16 experts. Limit top-k activation expansion
//! to one chunk and decode only the weight fragments used by each warp.

use anyhow::{bail, ensure, Context, Result};
use candle_core::cuda_backend::{
    cudarc::driver::{CudaSlice, CudaView, CudaViewMut, LaunchConfig, PushKernelArg},
    CudaDType, CudaDevice, WrapErr,
};
use candle_core::{op::BackpropOp, CudaStorage, Device, Layout, Storage, Tensor};
use half::{bf16, f16};

use super::super::packed::{PackedWeights, ROTATION};
use crate::fused::cu;

const CHUNK: usize = 4096;
const MAX_EXPERTS: usize = 256; // Shared keys and histogram bins in compact.cuh.

#[derive(Clone)]
pub(super) struct PackedExperts {
    gate_up: Stack,
    down: Stack,
}

#[derive(Clone)]
struct Stack {
    codes: Tensor,
    scales: Tensor,
}

impl PackedExperts {
    pub(super) fn load(packed: &PackedWeights, layer: usize, [e, h, i]: [usize; 3], device: &Device) -> Result<Self> {
        ensure!((1..=MAX_EXPERTS).contains(&e), "unsupported Gemma Expert Compact expert count {e}");
        let stack = |name, n, k| -> Result<Stack> {
            // expert_stack checks the CUDA placement, packed format and 64-wide
            // dimensions. The grouped kernel reads two consecutive bytes at once.
            let (codes, scales) = packed.expert_stack(layer, name, [e, n, k], device)?;
            ensure!(
                codes.dims3()? == (e, n, k / 2)
                    && scales.dims3()? == (e, n, k / 32)
                    && codes.layout().start_offset().is_multiple_of(2),
                "incompatible Gemma Expert Compact {name} in layer {layer}"
            );
            Ok(Stack { codes, scales })
        };
        Ok(Self { gate_up: stack("gate_up_proj", 2 * i, h)?, down: stack("down_proj", h, i)? })
    }

    // BF16 scores can tie at the selection boundary. Taking a prefix of Candle's
    // unstable argsort can admit different experts from torch.topk on CUDA.
    pub(super) fn top_k(&self, probs: &Tensor, top: usize) -> Result<Tensor> {
        let (rows, experts) = probs.dims2()?;
        ensure!(
            (1..=i32::MAX as usize).contains(&rows)
                && experts == self.down.codes.dim(0)?
                && (1..=experts).contains(&top),
            "invalid Gemma Expert Compact top-k shape"
        );
        let dev = probs.device().as_cuda_device()?;
        let (storage, layout) = probs.storage_and_layout();
        let probs = view::<f32>(dev, &storage, layout)?;
        let count = elements(rows, top)?;
        let kernel = kernel(dev, "gemma_moe_topk")?;
        // SAFETY: the kernel fills all rows of this fresh ID array before any
        // consumer or release on the owning stream.
        let mut ids = unsafe { dev.alloc::<u32>(count)? };
        let (e, k) = (experts as u32, top as u32);
        let mut args = kernel.builder();
        args.arg(&probs).arg(&mut ids).arg(&e).arg(&k);
        // SAFETY: one block per contiguous probability row. At most 256 scores
        // are ranked, with unique ranks, and exactly k indices written per row.
        // The full first warp sorts small selections. Both buffers are on this
        // device and live through enqueue on the stream that owns the output.
        unsafe { args.launch(grid(rows as u32, 1, e.next_multiple_of(32))) }.w()?;
        let ids = CudaStorage::wrap_cuda_slice(ids, dev.clone());
        Ok(Tensor::from_storage(Storage::Cuda(ids), (rows, top), BackpropOp::none(), false))
    }

    // ids and weights come directly from Moe::route, flat in [token, top-k] order.
    pub(super) fn forward(&self, x: &Tensor, ids: &Tensor, weights: &Tensor, top: usize) -> Result<Tensor> {
        let dev = x.device().as_cuda_device()?;
        let (m, h) = x.dims2()?;
        let (e, width, _) = self.down.codes.dims3()?;
        ensure!(
            m > 0 && h == width && (1..=e).contains(&top) && x.device().same_device(self.down.codes.device()),
            "incompatible Gemma Expert Compact input"
        );
        let count = elements(m, h)?;
        let pairs = elements(m, top)?;
        ensure!(ids.dims1()? == pairs && weights.dims1()? == pairs, "invalid Gemma expert routing shape");
        let (x_storage, x_layout) = x.storage_and_layout();
        let (id_storage, id_layout) = ids.storage_and_layout();
        let (w_storage, w_layout) = weights.storage_and_layout();
        ensure!(x_layout.start_offset().is_multiple_of(2), "unaligned Gemma expert BF16 input");
        let input = view::<bf16>(dev, &x_storage, x_layout)?;
        let ids = view::<u32>(dev, &id_storage, id_layout)?;
        let weights = view::<f32>(dev, &w_storage, w_layout)?;

        // SAFETY: each chunk fills its disjoint output view before the result is
        // exposed to Candle. All writes and release are ordered on this stream.
        let mut output = unsafe { dev.alloc::<bf16>(count)? };
        for start in (0..m).step_by(CHUNK) {
            let end = (start + CHUNK).min(m);
            let rows = start * h..end * h;
            let slots = start * top..end * top;
            let input = input.try_slice(rows.clone()).context("Gemma expert input range")?;
            let ids = ids.try_slice(slots.clone()).context("Gemma expert ID range")?;
            let weights = weights.try_slice(slots).context("Gemma expert weight range")?;
            let routes = Routes::new(dev, &ids, weights, e as u32, top as u32)?;
            let gu = routes.project(&self.gate_up, &input, false)?;
            let mid = gelu_mul(dev, &gu, ids.len())?;
            drop(gu);
            let down = routes.project(&self.down, &mid.as_view(), true)?;
            let dst = output.try_slice_mut(rows).context("Gemma expert output range")?;
            sum_slots(dev, &down, dst, h as u32, top as u32)?;
        }
        let output = CudaStorage::wrap_cuda_slice(output, dev.clone());
        Ok(Tensor::from_storage(Storage::Cuda(output), (m, h), BackpropOp::none(), false))
    }
}

fn elements(rows: usize, width: usize) -> Result<usize> {
    let n = rows.checked_mul(width).context("Gemma expert tensor size overflow")?;
    // The widest per-call elements are FP32 weights and u32 indices.
    ensure!(n <= u32::MAX as usize && n.checked_mul(4).is_some(), "Gemma expert tensor exceeds CUDA indexing");
    Ok(n)
}

fn view<'a, T: CudaDType>(dev: &CudaDevice, storage: &'a Storage, layout: &Layout) -> Result<CudaView<'a, T>> {
    let Storage::Cuda(data) = storage else { bail!("Gemma Expert Compact requires CUDA tensors") };
    ensure!(data.device.id() == dev.id(), "Gemma expert tensors must be on the input device");
    let (start, end) = layout.contiguous_offsets().context("non-contiguous Gemma expert tensor")?;
    data.as_cuda_slice::<T>()?.try_slice(start..end).context("invalid Gemma expert storage range")
}

fn kernel(dev: &CudaDevice, name: &str) -> candle_core::Result<cu::Kernel> {
    cu::func(dev, name, "basal_fused", cu::ptx)
}

fn grid(x: u32, y: u32, threads: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (x, y, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 }
}

struct Routes<'a> {
    dev: &'a CudaDevice,
    weights: CudaView<'a, f32>,
    top: u32,
    block_rows: u32,
    order: CudaSlice<u32>,
    tiles: CudaSlice<u32>,
}

impl<'a> Routes<'a> {
    fn new(
        dev: &'a CudaDevice,
        ids: &CudaView<'_, u32>,
        weights: CudaView<'a, f32>,
        experts: u32,
        top: u32,
    ) -> Result<Self> {
        let pairs = ids.len() as u32;
        let bm = if pairs < experts * 12 {
            16
        } else if pairs < experts * 40 {
            32
        } else {
            64
        };
        // Each nonempty expert uses ceil(count/bm) tiles. Bound the partial
        // tiles without reading the actual tile count back to the host.
        let limit = pairs.min(pairs.div_ceil(bm) + experts - 1);
        let mut tiles = dev.alloc_zeros::<u32>(3 * limit as usize)?;
        let mut order = dev.alloc_zeros::<u32>((pairs + experts) as usize)?;
        let count = kernel(dev, "gemma_moe_tiles")?;
        let mut args = count.builder();
        args.arg(ids).arg(&mut order).arg(&mut tiles).arg(&pairs).arg(&experts).arg(&bm);
        // SAFETY: one thread per histogram bin, at most 256 experts. The tail of
        // order has one prefix per expert. Each uint3 tile occupies three u32s
        // and unused descriptors stay zero. The buffers outlive this stream launch.
        unsafe { args.launch(grid(1, 1, MAX_EXPERTS as u32)) }.w()?;
        let sort = kernel(dev, "gemma_moe_order")?;
        let mut args = sort.builder();
        args.arg(ids).arg(&mut order).arg(&pairs);
        // SAFETY: IDs from the router are column indices in [0, experts).
        // One warp per expert writes only its counted range, together filling
        // a permutation of all pairs. Both buffers live through enqueue on
        // the stream that wrote the disjoint prefixes.
        unsafe { args.launch(grid(experts, 1, 32)) }.w()?;
        Ok(Self { dev, weights, top, block_rows: bm, order, tiles })
    }

    fn project(&self, stack: &Stack, x: &CudaView<'_, bf16>, down: bool) -> Result<CudaSlice<bf16>> {
        let (_, n, kp) = stack.codes.dims3()?;
        let k = 2 * kp;
        let pairs = self.weights.len();
        let rows = if down { pairs } else { pairs / self.top as usize };
        let count = elements(pairs, n)?;
        let rotated = rotate(self.dev, x, rows, k)?;
        let (q_storage, q_layout) = stack.codes.storage_and_layout();
        let (s_storage, s_layout) = stack.scales.storage_and_layout();
        let codes = view::<u8>(self.dev, &q_storage, q_layout)?;
        let scales = view::<f16>(self.dev, &s_storage, s_layout)?;
        let kernel = kernel(self.dev, "gemma_moe_w4")?;
        // SAFETY: the grouped launch initializes the entire [pairs, n] slice
        // before any read. The allocation belongs to the stream used below.
        let mut out = unsafe { self.dev.alloc::<bf16>(count)? };
        let (n, k, down) = (n as u32, k as u32, u32::from(down));
        let mut args = kernel.builder();
        args.arg(&rotated).arg(&codes).arg(&scales).arg(&self.order).arg(&self.tiles).arg(&self.weights);
        args.arg(&mut out).arg(&n).arg(&k).arg(&self.top).arg(&down);
        let config = grid(n / 64, (self.tiles.len() / 3) as u32, self.block_rows / 16 * 64);
        // SAFETY: load checked both stacks and aligned two-byte code reads.
        // N and K are multiples of 64. Each pair belongs to exactly one tile,
        // with two warps per 16 rows covering 64 columns. The permutation
        // indexes the weights and selects only valid rotated input rows. All
        // views live through enqueue on the device owning the immutable stacks
        // and the per-call temporaries. Their use and release are stream ordered.
        unsafe { args.launch(config) }.w()?;
        Ok(out)
    }
}

fn rotate(dev: &CudaDevice, input: &CudaView<'_, bf16>, rows: usize, k: usize) -> Result<CudaSlice<u32>> {
    ensure!(input.len() == elements(rows, k)?, "invalid Gemma expert rotation shape");
    let padded = elements(rows.next_multiple_of(16), k)?;
    let kernel = kernel(dev, "gemma_u1_rotate_bf16")?;
    // SAFETY: the rotation initializes all padded BF16 pairs in this owned
    // allocation before the grouped projection reads it on the same stream.
    let mut out = unsafe { dev.alloc::<u32>(padded / 2)? };
    let (m, k) = (rows as u32, k as u32);
    let mut args = kernel.builder();
    args.arg(input).arg(&mut out).arg(&m).arg(&k).arg(&ROTATION);
    // SAFETY: input is pair-aligned, k is a multiple of 64, and both counts
    // fit u32. Four warps write disjoint 16x16 tiles including the zero tail.
    // ROTATION is 16 u16s by value. Both buffers outlive enqueue on this stream.
    unsafe { args.launch(grid((padded as u32).div_ceil(4 * 16 * 16), 1, 128)) }.w()?;
    Ok(out)
}

fn gelu_mul(dev: &CudaDevice, gu: &CudaSlice<bf16>, pairs: usize) -> Result<CudaSlice<bf16>> {
    let count = gu.len() / 2;
    let width = (count / pairs) as u32;
    let kernel = kernel(dev, "gemma_moe_gelu")?;
    // SAFETY: one initialized element per gate/up pair after the launch below.
    // Both allocations stay alive through enqueue and use the owning stream.
    let mut mid = unsafe { dev.alloc::<bf16>(count)? };
    let mut args = kernel.builder();
    let total = count as u32;
    args.arg(gu).arg(&mut mid).arg(&width).arg(&total);
    // SAFETY: project produced contiguous [pairs, 2 * width] with u32 indexing.
    // Each thread writes a distinct element from the two halves of its row.
    // This stream orders the read after projection and before release.
    unsafe { args.launch(cu::cfg(count)) }.w()?;
    Ok(mid)
}

fn sum_slots(
    dev: &CudaDevice,
    weighted: &CudaSlice<bf16>,
    mut out: CudaViewMut<'_, bf16>,
    width: u32,
    top: u32,
) -> Result<()> {
    let kernel = kernel(dev, "gemma_moe_sum")?;
    let total = out.len() as u32;
    let mut args = kernel.builder();
    args.arg(weighted).arg(&mut out).arg(&width).arg(&top).arg(&total);
    // SAFETY: the down projection wrote [rows, top, width] in slot order.
    // Each thread fills one distinct element of the corresponding output view.
    // Both counts fit u32 and the views live through enqueue on this stream.
    unsafe { args.launch(cu::cfg(total as usize)) }.w()?;
    Ok(())
}
