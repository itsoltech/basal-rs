//! Gemma 4 text router and sparse feed-forward branch for Cortex Expert.

use anyhow::{ensure, Context, Result};
use basal_core::architecture::GemmaConfig;
use candle_core::{DType, Device, Storage, Tensor, D};

use super::{linear, norm, packed::PackedWeights};

#[cfg(feature = "cuda")]
mod compact;

#[derive(Clone)]
enum Experts {
    Dense {
        gate_up: Tensor,
        down: Tensor,
    },
    #[cfg(feature = "cuda")]
    Compact(compact::PackedExperts),
}

#[derive(Clone)]
pub(super) struct Moe {
    top_k: usize,
    router_scale: Tensor,
    router_proj: Tensor,
    per_expert_scale: Tensor,
    experts: Experts,
    pre_experts: Tensor,
    post_dense: Tensor,
    post_experts: Tensor,
}

impl Moe {
    pub(super) fn load(
        cfg: &GemmaConfig,
        get: &dyn Fn(&str, &[usize]) -> Result<Tensor>,
        compact: Option<(&PackedWeights, usize, &Device)>,
    ) -> Result<Self> {
        let moe = cfg.moe.as_ref().context("missing Gemma MoE configuration")?;
        let (h, e, i) = (cfg.hidden, moe.experts, moe.intermediate);
        ensure!(h > 0 && i > 0 && (1..=e).contains(&moe.top_k), "invalid Gemma MoE dimensions");
        let gate_up = i.checked_mul(2).context("Gemma expert gate/up dimension overflow")?;
        Ok(Self {
            top_k: moe.top_k,
            router_scale: get("router.scale", &[h])?,
            router_proj: get("router.proj.weight", &[e, h])?,
            per_expert_scale: get("router.per_expert_scale", &[e])?.to_dtype(DType::F32)?,
            experts: match compact {
                None => Experts::Dense {
                    gate_up: get("experts.gate_up_proj", &[e, gate_up, h])?,
                    down: get("experts.down_proj", &[e, h, i])?,
                },
                Some((packed, layer, device)) if device.is_metal() => Experts::Dense {
                    gate_up: packed.metal_expert_stack(layer, "gate_up_proj", [e, gate_up, h], device)?,
                    down: packed.metal_expert_stack(layer, "down_proj", [e, h, i], device)?,
                },
                #[cfg(feature = "cuda")]
                Some((packed, layer, device)) => {
                    Experts::Compact(compact::PackedExperts::load(packed, layer, [e, h, i], device)?)
                }
                #[cfg(not(feature = "cuda"))]
                Some(_) => anyhow::bail!("Gemma Expert Compact requires CUDA or Metal"),
            },
            pre_experts: get("pre_feedforward_layernorm_2.weight", &[h])?,
            post_dense: get("post_feedforward_layernorm_1.weight", &[h])?,
            post_experts: get("post_feedforward_layernorm_2.weight", &[h])?,
        })
    }

    // Both results are flattened in token-major order. Scaling by expert comes
    // after top-k selection and renormalization, all three in FP32.
    fn route(&self, x: &Tensor, eps: f64) -> Result<(Tensor, Tensor)> {
        let input = norm(x, None, eps)?.broadcast_mul(&self.router_scale.to_dtype(x.dtype())?)?;
        // The inverse root is a Python scalar in Transformers. PyTorch multiplies
        // in FP32 before rounding the result back to the projection input dtype.
        let input = (input.to_dtype(DType::F32)? * (x.dim(1)? as f64).powf(-0.5))?.to_dtype(x.dtype())?;
        let scores = linear(&input, &self.router_proj)?.to_dtype(DType::F32)?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let ids = match &self.experts {
            Experts::Dense { .. } => probs.arg_sort_last_dim(false)?.narrow(1, 0, self.top_k)?.contiguous()?,
            #[cfg(feature = "cuda")]
            Experts::Compact(experts) => experts.top_k(&probs, self.top_k)?,
        };
        let selected = probs.gather(&ids, 1)?;
        let weights = selected.broadcast_div(&selected.sum_keepdim(1)?)?.flatten_all()?;
        let ids = ids.flatten_all()?;
        let scale = self.per_expert_scale.index_select(&ids, 0)?;
        Ok((ids, (weights * scale)?))
    }

    fn dense_experts(
        &self,
        input: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        gate_up: &Tensor,
        down_proj: &Tensor,
    ) -> Result<Tensor> {
        // Only the selected IDs cross to the host. Visit experts in ascending
        // order for the same accumulation order as the upstream eager fallback.
        let mut groups = vec![Vec::new(); self.per_expert_scale.dims1()?];
        for (slot, id) in ids.to_vec1::<u32>()?.into_iter().enumerate() {
            let group = groups.get_mut(id as usize).context("Gemma router expert index out of range")?;
            group.push(u32::try_from(slot).context("too many Gemma expert assignments")?);
        }

        let device = input.device();
        let output = input.zeros_like()?;
        let intermediate = down_proj.dim(2)?;
        for (expert, slots) in groups.into_iter().enumerate() {
            if slots.is_empty() {
                continue;
            }
            let n = slots.len();
            let tokens = slots.iter().map(|&s| (s as usize / self.top_k) as u32).collect::<Vec<_>>();
            let tokens = Tensor::from_vec(tokens, n, device)?;
            let slots = Tensor::from_vec(slots, n, device)?;
            let rows = input.index_select(&tokens, 0)?;
            let gu = linear(&rows, &expert_weight(gate_up, expert, device)?)?;
            let gate = gu.narrow(1, 0, intermediate)?.to_dtype(DType::F32)?.gelu()?.to_dtype(input.dtype())?;
            let hidden = (gate * gu.narrow(1, intermediate, intermediate)?)?;
            let down = linear(&hidden, &expert_weight(down_proj, expert, device)?)?;
            let w = weights.index_select(&slots, 0)?.unsqueeze(1)?;
            let weighted = down.to_dtype(DType::F32)?.broadcast_mul(&w)?.to_dtype(input.dtype())?;
            let indices = tokens.unsqueeze(1)?.broadcast_as(weighted.shape())?.contiguous()?;
            output.scatter_add_set(&indices, &weighted, 0)?;
        }
        Ok(output)
    }

    // In a gated pass, residual here is the raw feed-forward mix before either
    // pre-norm. The caller applies the common post-norm and adds the skip path.
    pub(super) fn forward(
        &self,
        residual: &Tensor,
        dense_output: &Tensor,
        eps: f64,
        normalize: impl Fn(&Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        ensure!(residual.shape() == dense_output.shape(), "Gemma MoE branch shape mismatch");
        if residual.elem_count() == 0 {
            return Ok(residual.clone());
        }
        let x = residual.reshape(((), residual.dim(D::Minus1)?))?;
        let (ids, weights) = self.route(&x, eps)?;
        let input = normalize(&x, &self.pre_experts)?;
        let sparse = match &self.experts {
            Experts::Dense { gate_up, down } => self.dense_experts(&input, &ids, &weights, gate_up, down)?,
            #[cfg(feature = "cuda")]
            Experts::Compact(experts) => experts.forward(&input, &ids, &weights, self.top_k)?,
        };
        let sparse = sparse.reshape(residual.shape())?;
        let dense = normalize(dense_output, &self.post_dense)?;
        Ok((dense + normalize(&sparse, &self.post_experts)?)?)
    }
}

// Candle's to_device transfers the full backing storage even for a view.
// For host-resident stacks upload only the selected expert's matrix.
fn expert_weight(stack: &Tensor, expert: usize, device: &Device) -> Result<Tensor> {
    let matrix = stack.get(expert)?;
    if matrix.device().same_device(device) {
        return Ok(matrix);
    }
    let (storage, layout) = matrix.storage_and_layout();
    let Storage::Cpu(cpu) = &*storage else {
        anyhow::bail!("Gemma experts must reside on the host or the current device");
    };
    let (start, end) = layout.contiguous_offsets().context("non-contiguous Gemma expert weights")?;
    fn upload<T: candle_core::WithDType>(
        data: &[T],
        range: std::ops::Range<usize>,
        matrix: &Tensor,
        device: &Device,
    ) -> Result<Tensor> {
        let data = data.get(range).context("invalid Gemma expert weight range")?;
        Ok(Tensor::from_slice(data, matrix.shape(), device)?)
    }
    match matrix.dtype() {
        DType::BF16 => upload(cpu.as_slice::<half::bf16>()?, start..end, &matrix, device),
        DType::F16 => upload(cpu.as_slice::<half::f16>()?, start..end, &matrix, device),
        DType::F32 => upload(cpu.as_slice::<f32>()?, start..end, &matrix, device),
        _ => anyhow::bail!("unsupported Gemma expert storage"),
    }
}
