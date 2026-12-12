//! Optional storage for the existing single-GPU causal state cache. Templates and generation KV
//! always use their original representation. Only the GPU lane accesses these tensors.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use basal_core::pack::Packed;
use candle_core::{DType, Tensor};

use crate::{
    prefix_bytes, GpuBackend, Kernels, LayerKv, OnStage, PrefixKv, StageGates, StageKv, WorkClass, MIN_STATE_TOKENS,
};

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod disk;

pub(super) struct StateStore {
    pub(super) bits: usize,
    entries: VecDeque<Entry>,
    used: usize,
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    disk: Option<disk::Disk>,
}

struct Entry {
    bytes: usize,
    state: State,
}

enum State {
    Native(Arc<PrefixKv>),
    Packed { ids: Vec<u32>, chunks: OnStage<Vec<Chunk>> },
}

/// Candidates are ordered oldest first. Search backwards so a tie always keeps the newest
/// match. Only a prefix that fits may raise the lower bound or end the search.
fn longest_prefix<'a>(
    ids: &[u32],
    mut min_len: usize,
    candidates: impl DoubleEndedIterator<Item = &'a [u32]> + ExactSizeIterator,
    fits: impl Fn(usize) -> bool,
) -> Option<usize> {
    let mut best = None;
    for (i, candidate) in candidates.enumerate().rev() {
        let n = candidate.len();
        if n >= min_len && ids.starts_with(candidate) && fits(n) {
            if n == ids.len() {
                return Some(i);
            }
            best = Some(i);
            min_len = n + 1;
        }
    }
    best
}

impl State {
    fn ids(&self) -> &[u32] {
        match self {
            Self::Native(p) => &p.ids,
            Self::Packed { ids, .. } => ids,
        }
    }

    fn materialize(&self, backend: &GpuBackend) -> Result<Arc<PrefixKv>> {
        match self {
            Self::Native(p) => Ok(Arc::clone(p)),
            Self::Packed { ids, chunks } => {
                let mut kv = Vec::with_capacity(backend.cfg.num_layers);
                for chunk in chunks.get() {
                    chunk.unpack(&mut kv, backend, ids.len())?;
                }
                backend.restored_prefix(ids, kv)
            }
        }
    }
}

impl StateStore {
    pub(super) fn disk_budget(&self) -> u64 {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        return self.disk.as_ref().map_or(0, |disk| disk.budget());
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        0
    }

    pub(super) fn record_usage(&self, stats: &mut basal_core::CacheStats) {
        stats.state_entries = self.entries.len() as u64;
        stats.state_bytes = self.used as u64;
    }

    fn bytes(&self, backend: &GpuBackend, tokens: usize) -> usize {
        let c = &backend.cfg;
        if self.bits == 16 {
            return prefix_bytes(c, tokens, backend.tc_attention());
        }
        // One byte per code (including key padding), plus FP16 low and step per group.
        let k = tokens.div_ceil(KEY_GROUP) * (KEY_GROUP + 4) * c.head_dim;
        let v = tokens * (c.head_dim + 4 * (c.head_dim / value_group(c.head_dim)));
        (k + v) * c.kv_heads * c.num_layers
    }

    fn insert(&mut self, entry: Entry, budget: usize) -> u64 {
        let mut evicted = 0;
        while self.used > budget - entry.bytes {
            let Some(old) = self.entries.pop_front() else { break };
            self.used -= old.bytes;
            evicted += 1;
        }
        self.used += entry.bytes;
        self.entries.push_back(entry);
        evicted
    }
}

impl GpuBackend {
    pub(super) fn configure_state_cache(
        &mut self,
        bits: usize,
        dir: Option<&Path>,
        disk_bytes: u64,
        identity: &str,
    ) -> Result<()> {
        ensure!(self.state_cache_bytes > 0, "8-bit and disk state caches require a positive state cache budget");
        ensure!(
            !self.two_way_model && self.kernels == Kernels::Fused && self.stages.len() == 1,
            "8-bit and disk state caches require causal fused Llama on one GPU"
        );
        ensure!(
            self.state_store.is_none()
                && self.prefixes.is_empty()
                && self.generation.is_none()
                && self.clock == 0
                && self.stages[0].gate.is_none()
                && self.stop.is_none(),
            "configure state storage once before warmup, inference or lane creation"
        );
        // Bound both the raw representation (including hi/lo) and the padded 8-bit one.
        let c = &self.cfg;
        ensure!(
            c.max_positions
                .checked_add(KEY_GROUP)
                .and_then(|n| n.checked_mul(c.head_dim))
                .and_then(|n| n.checked_mul(c.kv_heads))
                .and_then(|n| n.checked_mul(c.num_layers))
                .and_then(|n| n.checked_mul(16))
                .is_some(),
            "state cache dimensions overflow"
        );
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        let disk = match dir {
            Some(path) => disk::Disk::open(path, disk_bytes, identity, bits, self).context("--state-cache-dir")?,
            None => None,
        };
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            let _ = (disk_bytes, identity);
            ensure!(dir.is_none(), "--state-cache-dir requires Linux or macOS");
        }
        self.state_store = Some(Box::new(StateStore {
            bits,
            entries: VecDeque::new(),
            used: 0,
            #[cfg(any(target_os = "linux", target_os = "macos"))]
            disk,
        }));
        Ok(())
    }

    /// Called only in the opt-in mode. Keep a materialized prefix once per batch, independently of
    /// the LRU, so a promotion in a later row cannot invalidate CUDA addresses of an earlier row.
    pub(super) fn stored_state(
        &mut self,
        gates: &mut StageGates<'_>,
        row: &Packed,
        template: Option<usize>,
        single: bool,
        active: &mut Vec<Arc<PrefixKv>>,
    ) -> Result<Option<usize>> {
        let store = self.state_store.as_ref().context("state storage was not configured")?;
        ensure!(
            self.stages[0].gate.as_ref().is_none_or(|(_, class)| *class == WorkClass::OnlineMain),
            "8-bit and disk state caches require a single online lane"
        );
        let np = template.map_or(0, |i| self.prefixes[i].ids.len());
        let root = row.state_len.min(row.ids.len().saturating_sub(1));
        if root <= np || self.state_cache_bytes == 0 {
            return Ok(None);
        }
        ensure!(
            root <= self.cfg.max_positions
                && (root <= row.prefix_len || row.last.len() == 1)
                && row.last.iter().all(|&i| i >= root)
                && row.pos.iter().take(root).copied().eq(0..root as u32)
                && row.ids[..root].iter().all(|&id| (id as usize) < self.cfg.vocab),
            "state cache requires a shared causal root before all readouts"
        );
        let ids = &row.ids[..root];
        let min_len = np + 1;
        let best = longest_prefix(ids, min_len, store.entries.iter().map(|e| e.state.ids()), |_| true);
        let matched = best.map_or(np, |i| store.entries[i].state.ids().len());
        // A longer active prefix may have been evicted by a disk promotion. On a tie, reuse
        // the earlier row's tensors and still refresh the memory LRU.
        let reuse = longest_prefix(ids, matched.max(min_len), active.iter().map(|p| p.ids.as_slice()), |_| true);
        let longest = reuse.map_or(matched, |i| active[i].ids.len());
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if let Some(disk) = &store.disk {
            if longest < root {
                if let Some((n, kv)) = disk.load(ids, longest, self, store)? {
                    // Promote raw disk data through the same encoder and decoder as a memory hit.
                    let state = if store.bits == 8 {
                        let packed = self.pack_state(&ids[..n], &kv)?;
                        drop(kv);
                        packed
                    } else {
                        State::Native(self.restored_prefix(&ids[..n], kv)?)
                    };
                    active.push(state.materialize(self)?);
                    self.keep_state(state)?;
                    self.state_cache_hits += 1;
                    return Ok(Some(active.len() - 1));
                }
            }
        }
        if longest > matched {
            self.state_cache_hits += 1;
            return Ok(reuse);
        }
        if let Some(i) = best {
            let index = match reuse {
                Some(index) => index,
                None => {
                    active.push(store.entries[i].state.materialize(self)?);
                    active.len() - 1
                }
            };
            let entries = &mut self.state_store.as_mut().context("state storage")?.entries;
            if let Some(entry) = entries.remove(i) {
                entries.push_back(entry);
            }
            self.state_cache_hits += 1;
            return Ok(Some(index));
        }
        if !single || root - np < MIN_STATE_TOKENS || store.bytes(self, root) > self.state_cache_bytes {
            return Ok(None);
        }
        self.state_cache_misses += 1;
        self.template_hits += u64::from(template.is_some());
        let mut parts = self.capture_prefix(gates, ids, template, false)?;
        let part = parts.first_mut().context("single GPU state capture")?.get_mut();
        // Without a template the captured K/V may be views of a much larger QKV allocation.
        if template.is_none() && store.bits == 16 {
            for (k, v) in &mut part.kv {
                *k = k.force_contiguous()?;
                *v = v.force_contiguous()?;
            }
        }
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if let Some(disk) = &store.disk {
            disk.save(ids, &part.kv);
        }
        // The cold suffix sees the original KV, as in upstream. Quantization affects future hits.
        let packed = if store.bits == 8 { Some(self.pack_state(ids, &part.kv)?) } else { None };
        let prefix = Arc::new(PrefixKv { ids: ids.to_vec(), parts, pinned: false, last_use: 0 });
        self.keep_state(packed.unwrap_or_else(|| State::Native(Arc::clone(&prefix))))?;
        active.push(prefix);
        Ok(Some(active.len() - 1))
    }

    fn pack_state(&self, ids: &[u32], kv: &[(Tensor, Tensor)]) -> Result<State> {
        let chunks = kv.chunks(layers_per_chunk(kv)).map(Chunk::pack).collect::<Result<Vec<_>>>()?;
        Ok(State::Packed {
            ids: ids.to_vec(),
            chunks: OnStage::new(self.first_device(), false, &self.lineage.health, chunks),
        })
    }

    fn keep_state(&mut self, state: State) -> Result<()> {
        let bytes = self.state_store.as_ref().context("state storage")?.bytes(self, state.ids().len());
        ensure!(bytes <= self.state_cache_bytes, "state exceeds memory budget");
        let store = self.state_store.as_mut().context("state storage")?;
        self.state_cache_evictions += store.insert(Entry { bytes, state }, self.state_cache_bytes);
        self.state_cache_inserts += 1;
        Ok(())
    }

    fn restored_prefix(&self, ids: &[u32], kv: LayerKv) -> Result<Arc<PrefixKv>> {
        ensure!(kv.len() == self.cfg.num_layers, "incomplete cached state");
        let hl = self.split_kv(&kv)?;
        let parts = vec![OnStage::new(self.first_device(), false, &self.lineage.health, StageKv { kv, hl })];
        Ok(Arc::new(PrefixKv { ids: ids.to_vec(), parts, pinned: false, last_use: 0 }))
    }
}

const KEY_GROUP: usize = 128;

fn value_group(d: usize) -> usize {
    if d.is_multiple_of(64) {
        64
    } else {
        d
    }
}

/// Match upstream's 16 MiB stacking target per K or V, with at least one layer at a time.
fn layers_per_chunk(kv: &[(Tensor, Tensor)]) -> usize {
    // Every captured state has at least one layer and at least one token.
    ((16 << 20) / (kv[0].0.elem_count() * 4)).max(1)
}

struct Chunk {
    layers: usize,
    k: Quantized,
    v: Quantized,
}

struct Quantized {
    codes: Tensor,
    low: Tensor,
    step: Tensor,
}

impl Chunk {
    fn pack(kv: &[(Tensor, Tensor)]) -> Result<Self> {
        let layers = kv.len();
        let (_, h, t, d) = kv[0].0.dims4()?;
        let heads = h * layers;
        let keys = Tensor::cat(&kv.iter().map(|(k, _)| k).collect::<Vec<_>>(), 0)?.reshape((heads, t, d))?;
        let padded = t.next_multiple_of(KEY_GROUP);
        let keys = if padded == t {
            keys
        } else {
            // Repeat the last token so padding cannot change a group's extrema.
            let tail = keys.narrow(1, t - 1, 1)?.broadcast_as((heads, padded - t, d))?.contiguous()?;
            Tensor::cat(&[keys, tail], 1)?
        };
        let k = Quantized::pack(keys.reshape((heads, padded / KEY_GROUP, KEY_GROUP, d))?, 2)?;
        let g = value_group(d);
        let values = Tensor::cat(&kv.iter().map(|(_, v)| v).collect::<Vec<_>>(), 0)?;
        let v = Quantized::pack(values.reshape((heads, t, d / g, g))?, 3)?;
        Ok(Self { layers, k, v })
    }

    fn unpack(&self, kv: &mut LayerKv, backend: &GpuBackend, t: usize) -> Result<()> {
        let (h, d) = (backend.cfg.kv_heads, backend.cfg.head_dim);
        let hilo = backend.tc_attention();
        let k = self
            .k
            .unpack(hilo)?
            .reshape((self.layers, h, t.next_multiple_of(KEY_GROUP), d))?
            .narrow(2, 0, t)?
            .contiguous()?;
        let v = self.v.unpack(hilo)?.reshape((self.layers, h, t, d))?;
        for i in 0..self.layers {
            kv.push((k.narrow(0, i, 1)?, v.narrow(0, i, 1)?));
        }
        Ok(())
    }
}

impl Quantized {
    fn pack(x: Tensor, dim: usize) -> Result<Self> {
        let low = x.min_keepdim(dim)?.clamp(-65504f32, 65504f32)?.to_dtype(DType::F16)?;
        let high = x.max_keepdim(dim)?.clamp(-65504f32, 65504f32)?;
        let base = low.to_dtype(DType::F32)?;
        let step = ((high - &base)? / 255.)?.to_dtype(DType::F16)?.maximum(1f32 / 16384.)?;
        let q = x.broadcast_sub(&base)?.broadcast_div(&step.to_dtype(DType::F32)?)?.clamp(0f32, 255f32)?;
        // Unit spacing in [2^23, 2^24) rounds these nonnegative FP32 values to nearest, ties
        // to even (torch.round). Candle's round on CUDA instead breaks ties away from zero.
        let codes = ((q + 8388608.)? - 8388608.)?.to_dtype(DType::U8)?;
        Ok(Self { codes, low, step })
    }

    fn unpack(&self, hilo: bool) -> Result<Tensor> {
        let x = self
            .codes
            .to_dtype(DType::F32)?
            .broadcast_mul(&self.step.to_dtype(DType::F32)?)?
            .broadcast_add(&self.low.to_dtype(DType::F32)?)?;
        // Rounding the step to FP16 can put a reconstructed extremum slightly above 65504.
        // CUDA's split_hilo casts to FP16 and subtracts that high plane from the original.
        Ok(if hilo { x.clamp(-65504f32, 65504f32)? } else { x })
    }
}
