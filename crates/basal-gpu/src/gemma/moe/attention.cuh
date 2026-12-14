// Expert Compact prefill. One warp owns 16 queries and 256 output features.
// Sliding attention visits 64 keys at a time in reverse order (FA2). Global
// attention visits 32 in ascending order (varloop_attn512_twoway).
template <int D, int BN>
__device__ __forceinline__ void compact_attention(const unsigned *q, const unsigned *k,
                                                  const unsigned short *v, unsigned *o, int n, int heads,
                                                  int kvheads, int window, bool full) {
    constexpr bool sliding = D == 256;
    constexpr int C = BN / 8;
    const int row0 = blockIdx.x * 16, h = blockIdx.y, kvh = h / (heads / kvheads);
    const int lane = threadIdx.x, r = lane / 4, p = lane % 4;
    const int row = row0 + r, dv = blockIdx.z * 256;
    // Each group of four lanes shares two rows, eight positions apart.
    float acc[32][4] = {};
    float maximum[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    const int first = sliding ? max(0, (row0 + 1 - window) / BN) : 0;
    const int last = (full ? n - 1 : min(n - 1, row0 + 15)) / BN;
    for (int t = 0; t <= last - first; t++) {
        const int base = (sliding ? last - t : first + t) * BN;
        // Each mma accumulates QK^T for eight keys.
        float dots[C][4] = {};
#pragma unroll 1
        for (int d = 0; d < D / 2; d += 8) {
            const int a = (row * heads + h) * (D / 2) + d + p, b = a + 8 * heads * (D / 2);
            const uint4 qa = make_uint4(row < n ? q[a] : 0, row + 8 < n ? q[b] : 0, row < n ? q[a + 4] : 0,
                                        row + 8 < n ? q[b + 4] : 0);
#pragma unroll
            for (int j = 0; j < C; j++) {
                const int key = base + 8 * j + r;
                const int ix = (key * kvheads + kvh) * (D / 2) + d + p;
                u1_mma(dots[j], qa, make_uint2(key < n ? k[ix] : 0, key < n ? k[ix + 4] : 0));
            }
        }
        // Rescale the old partial result and denominator when the maximum changes.
        // A trailing causal block can be completely masked for an earlier row.
        // FA2 subtracts raw maxima for alpha but scales both operands separately
        // for the exponentials. Triton works in base two throughout.
        constexpr float log2e = 1.4426950408889634f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int pos = row + i * 8;
            float m = maximum[i];
#pragma unroll
            for (int j = 0; j < C; ++j) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int col = base + j * 8 + p * 2 + u;
                    float &x = dots[j][i * 2 + u];
                    bool valid = col < n && (full || col <= pos) && (!sliding || pos - col < window);
                    x = valid ? (sliding ? x : __fmul_rn(x, log2e)) : -INFINITY;
                    m = fmaxf(m, x);
                }
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
            const float ref = m == -INFINITY ? 0.f : m;
            float alpha = exp2f((maximum[i] - ref) * (sliding ? log2e : 1.f));
            maximum[i] = m;
            float total = sliding ? sum[i] * alpha : 0.f;
#pragma unroll
            for (int j = 0; j < C; ++j) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    float &x = dots[j][i * 2 + u];
                    x = sliding ? exp2f(__fmul_rn(x, log2e) - __fmul_rn(ref, log2e)) : exp2f(x - ref);
                    if constexpr (sliding)
                        total += x;
                }
            }
            if constexpr (!sliding) {
                // Match Triton's reduction within each eight-key fragment, then
                // across the four fragments, before adding the previous tile.
                float partial[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float y = dots[j][i * 2] + dots[j][i * 2 + 1];
                    y += __shfl_xor_sync(0xffffffff, y, 2);
                    y += __shfl_xor_sync(0xffffffff, y, 1);
                    partial[j] = y;
                }
                total = fmaf(sum[i], alpha, (partial[0] + partial[2]) + (partial[1] + partial[3]));
            }
            sum[i] = total;
#pragma unroll
            for (int d = 0; d < 32; ++d) {
                acc[d][i * 2] *= alpha;
                acc[d][i * 2 + 1] *= alpha;
            }
        }
        // Round the unnormalized exponentials to BF16 for PV. The denominator
        // stays in FP32 until all key tiles have contributed.
#pragma unroll
        for (int j = 0; j < C; j += 2) {
            uint4 a =
                make_uint4(u1_pair(dots[j][0], dots[j][1]), u1_pair(dots[j][2], dots[j][3]),
                           u1_pair(dots[j + 1][0], dots[j + 1][1]), u1_pair(dots[j + 1][2], dots[j + 1][3]));
#pragma unroll
            for (int d = 0; d < 32; ++d) {
                const int key = base + j * 8 + p * 2;
                auto part = [&](int pos) {
                    return pos < n ? v[(pos * kvheads + kvh) * D + dv + 8 * d + r] : 0u;
                };
                u1_mma(acc[d], a,
                       make_uint2(part(key) | (part(key + 1) << 16), part(key + 8) | (part(key + 9) << 16)));
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float s = sum[i];
        if constexpr (sliding) {
            s += __shfl_xor_sync(0xffffffff, s, 2);
            s += __shfl_xor_sync(0xffffffff, s, 1);
        }
        auto scale = [&](float x) {
            if constexpr (sliding)
                return x * (1.f / s);
            return __fdividef(x, s);
        };
        if (row + 8 * i < n) {
#pragma unroll
            for (int d = 0; d < 32; ++d) {
                o[((row + 8 * i) * heads + h) * (D / 2) + dv / 2 + 4 * d + p] =
                    u1_pair(scale(acc[d][i * 2]), scale(acc[d][i * 2 + 1]));
            }
        }
    }
}

extern "C" __global__ void gemma_expert_attention(const unsigned *q, const unsigned *k,
                                                  const unsigned short *v, unsigned *o, int n, int heads,
                                                  int kvheads, int window, int full) {
    if (window > 0)
        compact_attention<256, 64>(q, k, v, o, n, heads, kvheads, window, false);
    else
        compact_attention<512, 32>(q, k, v, o, n, heads, kvheads, 0, full != 0);
}
