// Gemma Mini, basal/blockquant.py. Included after u1_mma and u1_pair.
// One warp quantizes a 1 x 128 block. Store 32 such rows together for the
// projection warp: scales [N/32, K/128, 32], words [N/32, K/128, step, j, lane].
extern "C" __global__ void gemma_w8a16_quantize(const __nv_bfloat16 *w, unsigned *codes, float *scales,
                                               unsigned groups) {
    const unsigned step = threadIdx.x / 4, pair = threadIdx.x % 4;
    const unsigned at = blockIdx.x * 128 + step * 16 + pair * 2;
    float values[4];
    unsigned peak = 0;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        // Interleave both B registers: bytes 0,2 are the low pair and 1,3 the pair eight apart.
        values[i] = __bfloat162float(w[at + (i % 2) * 8 + i / 2]);
        // Absolute FP32 bit patterns order NaNs above infinity, as needed for amax.
        peak = max(peak, __float_as_uint(values[i]) & 0x7fffffffu);
    }
    const float amax = __uint_as_float(__reduce_max_sync(0xffffffffu, peak));
    // PyTorch CUDA divides by a host scalar via its FP32 reciprocal. Division
    // by the scale tensor below is a correctly rounded FP32 division.
    const float scale = (amax < 1e-12f ? 1e-12f : amax) * (1.0f / 127.0f);
    const unsigned col = blockIdx.x / groups;
    const unsigned tile = (col / 32) * groups + blockIdx.x % groups;
    if (threadIdx.x == 0) scales[tile * 32 + col % 32] = scale;
    unsigned word = 0;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const float q = __fdiv_rn(values[i], scale);
        const int code = isnan(q) ? 0 : max(-127, min(127, __float2int_rn(q)));
        word |= (unsigned(code) & 0xffu) << (8 * i);
    }
    // Four lanes per column: (col % 32) * 4 + pair = j * 32 + lane in the projection.
    codes[(tile * 8 + step) * 128 + (col % 32) * 4 + pair] = word;
}

// Decode two signed bytes in bits 0..7 and 16..23. The low seven bits give
// BF16 128 + (code & 127). Subtract 128 for nonnegative codes and 256 for
// negative ones. Both operands and the result (including +0) are exact.
__device__ __forceinline__ unsigned w8a16_pair(unsigned bytes) {
    const unsigned biased = (bytes & 0x007f007fu) | 0x43004300u;
    const unsigned offset = (bytes & 0x00800080u) | 0xc300c300u;
    unsigned pair;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(pair) : "r"(biased), "r"(0x3f803f80u), "r"(offset));
    return pair;
}

// Each warp computes 32 x 32. A holds BF16 pairs, B converts signed pairs
// exactly to BF16 in registers. Only the completed 128-wide dot is scaled.
extern "C" __global__ void gemma_w8a16_mm(const unsigned *x, const unsigned *codes, const float2 *scales,
                                          unsigned *out, unsigned m, unsigned n, unsigned k) {
    const unsigned lane = threadIdx.x;
    const unsigned row = (blockIdx.z * gridDim.y + blockIdx.y) * 32 + lane / 4;
    const unsigned col = blockIdx.x * 32;
    const unsigned pair = lane % 4, groups = k / 128;
    const unsigned out_col = col + pair * 2;
    float acc[2][4][4] = {};
    for (unsigned group = 0; group < groups; ++group) {
        const unsigned tile = (col / 32) * groups + group;
        float dot[2][4][4] = {};
        // Triton accumulates the second BK=64 dot into the first one's FP32 result.
#pragma unroll
        for (unsigned step = 0; step < 8; ++step) {
            const unsigned p = group * 64 + step * 8 + pair;
            uint4 a[2];
            // All lanes participate in the MMA. Only valid rows are stored.
#pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                const unsigned lo = min(row + i * 16, m - 1) * (k / 2) + p;
                const unsigned hi = min(row + i * 16 + 8, m - 1) * (k / 2) + p;
                a[i] = make_uint4(x[lo], x[hi], x[lo + 4], x[hi + 4]);
            }
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned word = codes[(tile * 8 + step) * 128 + j * 32 + lane];
                const uint2 b = make_uint2(w8a16_pair(word), w8a16_pair(word >> 8));
                u1_mma(dot[0][j], a[0], b);
                u1_mma(dot[1][j], a[1], b);
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const float2 scale = scales[tile * 16 + j * 4 + pair];
#pragma unroll
            for (unsigned e = 0; e < 4; ++e) {
                const float s = e % 2 ? scale.y : scale.x;
#pragma unroll
                for (unsigned i = 0; i < 2; ++i)
                    acc[i][j][e] = fmaf(dot[i][j][e], s, acc[i][j][e]);
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned r = row + i * 8;
        if (r >= m) continue;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const float *v = acc[i / 2][j] + (i % 2) * 2;
            out[(r * n + out_col + j * 8) / 2] = u1_pair(v[0], v[1]);
        }
    }
}

// At most eight readout rows. Split independent K=128 dots across eight warps.
// Warp zero then applies the scales in the same order as the full projection.
// Launch with 256 threads, K <= 10240 and one block per eight output columns.
extern "C" __global__ void gemma_w8a16_readout(const unsigned *x, const unsigned *codes, const float2 *scales,
                                               unsigned *out, unsigned m, unsigned n, unsigned k) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned row = lane / 4, pair = lane % 4;
    const unsigned groups = k / 128, base = (blockIdx.x / 4) * groups;
    const unsigned j = blockIdx.x % 4;
    __shared__ float2 sums[80][32];
    for (unsigned group = warp; group < groups; group += 8) {
        float dot[4] = {};
#pragma unroll
        for (unsigned step = 0; step < 8; ++step) {
            const unsigned p = min(row, m - 1) * (k / 2) + group * 64 + step * 8 + pair;
            // Only rows 0..7 of the 16x8 MMA contribute to the output.
            const uint4 a = make_uint4(x[p], 0, x[p + 4], 0);
            const unsigned word = codes[((base + group) * 8 + step) * 128 + j * 32 + lane];
            const uint2 b = make_uint2(w8a16_pair(word), w8a16_pair(word >> 8));
            u1_mma(dot, a, b);
        }
        sums[group][lane] = make_float2(dot[0], dot[1]);
    }
    __syncthreads();
    if (warp == 0 && row < m) {
        float2 acc = {};
        for (unsigned group = 0; group < groups; ++group) {
            const float2 scale = scales[(base + group) * 16 + j * 4 + pair];
            const float2 v = sums[group][lane];
            acc.x = fmaf(v.x, scale.x, acc.x);
            acc.y = fmaf(v.y, scale.y, acc.y);
        }
        out[row * (n / 2) + blockIdx.x * 4 + pair] = u1_pair(acc.x, acc.y);
    }
}

// One 128-thread block (four warps) shares a 64 x 128 activation tile. Swizzle 16-byte segments
// within each row as in the attention kernel. ldsm4 moves raw BF16 bits.
__device__ __forceinline__ void w8a16_copy(__half *dst, const __nv_bfloat16 *x, unsigned row,
                                           unsigned m, unsigned k, unsigned group) {
    static_assert(ATT_HD == 128, "tc_at must use a stride of 128 for W8A16");
    const unsigned r = threadIdx.x / 16, col = (threadIdx.x % 16) * 8;
    // The swizzle repeats every eight rows for both cp.async and ldsm4.
    dst += tc_at<true>(r, col);
#pragma unroll
    for (unsigned i = 0; i < 64; i += 8) {
        const unsigned src_row = row + r + i;
        const unsigned at = min(src_row, m - 1) * k + group * 128 + col;
        cp_async16(dst + i * 128, x + at, src_row < m ? 16 : 0);
    }
    cp_async_commit();
}

// Each warp covers 64 x 16, reusing each decoded B fragment for four MMAs.
extern "C" __global__ void gemma_w8a16_large(const __nv_bfloat16 *x, const unsigned *codes, const float2 *scales,
                                             unsigned *out, unsigned m, unsigned n, unsigned k) {
    __shared__ __align__(16) __half a[2][64 * 128];
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32, pair = lane % 4;
    const unsigned row = (blockIdx.z * gridDim.y + blockIdx.y) * 64;
    const unsigned col = blockIdx.x * 64 + warp * 16;
    const unsigned groups = k / 128, first_j = (warp % 2) * 2;
    float acc[4][2][4] = {};
    w8a16_copy(a[0], x, row, m, k, 0);
    for (unsigned group = 0; group < groups; ++group) {
        const unsigned slot = group % 2, tile = (col / 32) * groups + group;
        // Fetch the warp's half of a 32-column weight tile while A is in flight.
        const unsigned *w = codes + tile * 1024 + first_j * 32 + lane;
        float2 scale[2];
        unsigned words[8][2];
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            scale[j] = scales[tile * 16 + (first_j + j) * 4 + pair];
#pragma unroll
            for (unsigned step = 0; step < 8; ++step)
                words[step][j] = w[step * 128 + j * 32];
        }
        cp_async_wait<0>();
        // All copies into this slot and all reads of the previous slot
        // must finish before the block reads one and refills the other.
        __syncthreads();
        if (group + 1 < groups) w8a16_copy(a[slot ^ 1], x, row, m, k, group + 1);
        float dot[4][2][4] = {};
#pragma unroll
        for (unsigned step = 0; step < 8; ++step) {
            uint2 b[2];
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                const unsigned word = words[step][j];
                b[j] = make_uint2(w8a16_pair(word), w8a16_pair(word >> 8));
            }
            const __half *src = a[slot] + tc_at<true>(lane % 16, step * 16 + lane / 16 * 8);
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                unsigned frag[4];
                ldsm4(frag, src + i * 16 * 128);
                const uint4 v = make_uint4(frag[0], frag[1], frag[2], frag[3]);
                u1_mma(dot[i][0], v, b[0]);
                u1_mma(dot[i][1], v, b[1]);
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
#pragma unroll
            for (unsigned e = 0; e < 4; ++e) {
                const float s = e % 2 ? scale[j].y : scale[j].x;
#pragma unroll
                for (unsigned i = 0; i < 4; ++i)
                    acc[i][j][e] = fmaf(dot[i][j][e], s, acc[i][j][e]);
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned r = row + i * 8 + lane / 4;
        if (r >= m) continue;
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const float *v = acc[i / 2][j] + (i % 2) * 2;
            out[(r * n + col + j * 8) / 2 + pair] = u1_pair(v[0], v[1]);
        }
    }
}
