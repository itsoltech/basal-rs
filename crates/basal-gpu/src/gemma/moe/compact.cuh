// Gemma Expert Compact (basal/compact_experts.py). Included after the U1 rotation
// and MMA helpers in kernels.cu. All routing data stays on this CUDA stream.

// PyTorch 2.13 CUDA TensorTopK selects the first tied IDs at the cutoff.
// For up to 32 winners (eight in Expert Compact), Sort.cu then applies a
// 32-way bitonic sort to the two runs produced by the selection.
extern "C" __global__ void gemma_moe_topk(const float *probs, unsigned *ids, unsigned experts, unsigned top) {
    __shared__ unsigned keys[256], chosen[32], cutoff;
    const unsigned e = threadIdx.x;
    ids += (size_t)blockIdx.x * top;
    if (e < experts) {
        const float p = probs[(size_t)blockIdx.x * experts + e];
        // Softmax is nonnegative. Reserve zero for padding and sort NaNs first.
        keys[e] = isnan(p) ? 0xffffffffu : __float_as_uint(p) + 1;
    }
    __syncthreads();
    unsigned rank = 0;
    if (e < experts) {
        for (unsigned j = 0; j < experts && rank < top; ++j)
            rank += keys[j] > keys[e] || (keys[j] == keys[e] && j < e);
        if (rank == top - 1) cutoff = keys[e];
        if (top > 32 && rank < top) ids[rank] = e;
    }
    if (top > 32) return;
    __syncthreads();
    if (e < experts && rank < top) {
        // Strictly higher scores arrive in expert order. Equal-to-cutoff
        // winners are already in their final run at the end of the selection.
        if (keys[e] > cutoff) {
            rank = 0;
            for (unsigned j = 0; j < e; ++j) rank += keys[j] > cutoff;
        }
        chosen[rank] = e;
    }
    __syncthreads();
    if (e >= 32) return;
    unsigned id = e < top ? chosen[e] : 0;
    unsigned key = e < top ? keys[id] : 0;
#pragma unroll
    for (unsigned size = 2; size <= 32; size *= 2) {
#pragma unroll
        for (unsigned distance = size / 2; distance; distance /= 2) {
            const unsigned other = __shfl_xor_sync(0xffffffff, key, distance);
            const unsigned other_id = __shfl_xor_sync(0xffffffff, id, distance);
            const bool left_greater = e & distance ? other > key : key > other;
            // Descending comparators also exchange equal items in this sort.
            if (left_greater != ((e & size) == 0)) {
                key = other;
                id = other_id;
            }
        }
    }
    if (e < top) ids[e] = id;
}

// One block counts the selected slots, then one thread per expert writes its
// exclusive prefix and disjoint row tiles. The unused tile descriptors stay zero.
extern "C" __global__ void gemma_moe_tiles(const unsigned *ids, unsigned *order, uint3 *tiles,
                                           unsigned pairs, unsigned experts, unsigned bm) {
    __shared__ unsigned counts[256];
    const unsigned e = threadIdx.x;
    counts[e] = 0;
    __syncthreads();
    for (unsigned slot = e; slot < pairs; slot += blockDim.x) {
        const unsigned id = ids[slot];
        if (id < experts) atomicAdd(counts + id, 1u);
    }
    __syncthreads();
    if (e >= experts) return;
    unsigned first = 0, tile = 0;
    for (unsigned prev = 0; prev < e; ++prev) {
        first += counts[prev];
        tile += (counts[prev] + bm - 1) / bm;
    }
    order[pairs + e] = first;
    const unsigned end = first + counts[e];
    for (unsigned row = first; row < end; row += bm)
        tiles[tile++] = make_uint3(e, row, min(row + bm, end));
}

// Stable counting sort. One warp per expert visits slots in token/top-k order.
// The rank within each ballot and the running prefix never depend on scheduling.
extern "C" __global__ void gemma_moe_order(const unsigned *ids, unsigned *order, unsigned pairs) {
    const unsigned e = blockIdx.x, lane = threadIdx.x;
    unsigned first = order[pairs + e];
    for (unsigned base = 0; base < pairs; base += 32) {
        const unsigned slot = base + lane;
        const bool selected = slot < pairs && ids[slot] == e;
        const unsigned mask = __ballot_sync(0xffffffff, selected);
        if (selected) order[first + __popc(mask & ((1u << lane) - 1))] = slot;
        first += __popc(mask);
    }
}

// gemma_u1_rotate_bf16 stores a 16x16 tile as 32 uint4 fragments. Gather
// the two pairs from one source row, which can be in either half of its tile.
__device__ __forceinline__ uint2 moe_row(const uint4 *rotated, unsigned row, unsigned k16,
                                         unsigned col, unsigned pair) {
    const uint4 v = rotated[((row / 16) * k16 + col) * 32 + (row % 8) * 4 + pair];
    return row & 8 ? make_uint2(v.y, v.w) : make_uint2(v.x, v.z);
}

// Each warp owns 16 rows and 32 columns of a single expert. Gate/up gathers
// rotated token rows once per K step. Down reads the sorted intermediate rows
// and scatters weighted BF16 values back to their original top-k slots.
template <unsigned Groups>
__device__ __forceinline__ void moe_w4(const uint4 *rotated, const unsigned short *codes, const __half *scales,
                                       const unsigned *order, const uint3 *tiles, const float *prob,
                                       __nv_bfloat16 *out, unsigned n, unsigned k, unsigned top, unsigned down) {
    const uint3 tile = tiles[blockIdx.y];
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = lane / 4, pair = lane % 4;
    const unsigned first = tile.y + (warp / 2) * 16;
    if (first >= tile.z) return;
    const unsigned col = blockIdx.x * 64 + (warp % 2) * 32;
    const unsigned r0 = first + row, r1 = r0 + 8;
    const unsigned slot0 = r0 < tile.z ? order[r0] : 0;
    const unsigned slot1 = r1 < tile.z ? order[r1] : 0;
    const unsigned src0 = down ? min(r0, tile.z - 1) : slot0 / top;
    const unsigned src1 = down ? min(r1, tile.z - 1) : slot1 / top;
    const unsigned ng = k / 32;
    float acc[4][4] = {};
    for (unsigned base = 0; base < ng; base += Groups) {
        uint4 a[2][Groups];
#pragma unroll
        for (unsigned part = 0; part < 2; ++part) {
#pragma unroll
            for (unsigned g = 0; g < Groups; ++g) {
                const unsigned kc = 2 * (base + g) + part;
                const uint2 x = moe_row(rotated, src0, 2 * ng, kc, pair);
                const uint2 y = moe_row(rotated, src1, 2 * ng, kc, pair);
                a[part][g] = make_uint4(x.x, y.x, x.y, y.y);
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const size_t weight = (size_t)tile.x * n + col + j * 8 + row;
            // Triton accumulates all the low nibbles before any high ones in
            // each 64- or 32-byte K tile. Each pair uses an FP16 scale product.
#pragma unroll
            for (unsigned part = 0; part < 2; ++part) {
#pragma unroll
                for (unsigned g = 0; g < Groups; ++g) {
                    const size_t at = weight * ng + base + g;
                    const unsigned short *q = codes + at * 8;
                    const __half s = scales[at];
                    const uint2 b = make_uint2(u1_weight_pair<true>(q[pair] >> (part * 4), s),
                                               u1_weight_pair<true>(q[pair + 4] >> (part * 4), s));
                    u1_mma(acc[j], a[part][g], b);
                }
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned r = i ? r1 : r0, slot = i ? slot1 : slot0;
        if (r >= tile.z) continue;
        const unsigned dest = down ? slot : r;
        const __nv_bfloat16 p = down ? __float2bfloat16_rn(prob[slot]) : __float2bfloat16_rn(1.f);
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
#pragma unroll
            for (unsigned c = 0; c < 2; ++c) {
                const __nv_bfloat16 value = __float2bfloat16_rn(acc[j][i * 2 + c]);
                out[(size_t)dest * n + col + j * 8 + pair * 2 + c] = down ? __hmul_rn(value, p) : value;
            }
        }
    }
}

extern "C" __global__ void gemma_moe_w4(const uint4 *rotated, const unsigned short *codes, const __half *scales,
                                        const unsigned *order, const uint3 *tiles, const float *prob,
                                        __nv_bfloat16 *out, unsigned n, unsigned k, unsigned top, unsigned down) {
    if (k % 128 == 0)
        moe_w4<4>(rotated, codes, scales, order, tiles, prob, out, n, k, top, down);
    else
        moe_w4<2>(rotated, codes, scales, order, tiles, prob, out, n, k, top, down);
}

// varloop_kernels._gemma_gelu_mul_k uses sigmoid to form tanh and rounds
// the gate to BF16 before the FP32 product with up.
extern "C" __global__ void gemma_moe_gelu(const __nv_bfloat16 *gu, __nv_bfloat16 *mid,
                                          unsigned width, unsigned total) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    const unsigned gate = (id / width) * (2 * width) + id % width;
    const float g = to_f(gu[gate]);
    const float c = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    const float sigmoid = __fdividef(1.f, 1.f + ex2(-2.f * c * 1.4426950408889634f));
    const float act = rt<__nv_bfloat16>(0.5f * g * (1.f + (2.f * sigmoid - 1.f)));
    mid[id] = __float2bfloat16_rn(act * to_f(gu[gate + width]));
}

// PyTorch CUDA ReduceSumProdKernel.cu and Reduce.cuh use four FP32
// accumulators per output for the short strided BF16 sum [tokens, 8, width].
extern "C" __global__ void gemma_moe_sum(const __nv_bfloat16 *weighted, __nv_bfloat16 *out,
                                         unsigned width, unsigned top, unsigned total) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    const unsigned start = (id / width) * top * width + id % width;
    float sum[4] = {};
    for (unsigned base = 0; base < top; base += 4) {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            if (base + j < top) sum[j] += to_f(weighted[start + (base + j) * width]);
    }
    out[id] = __float2bfloat16_rn(sum[0] + sum[1] + sum[2] + sum[3]);
}
