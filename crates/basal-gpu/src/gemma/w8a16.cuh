// Gemma Mini, basal/blockquant.py. Included after u1_mma and u1_pair.
// One warp owns a single 1 x 128 block of a BF16 weight row.
extern "C" __global__ void gemma_w8a16_quantize(const __nv_bfloat16 *w, signed char *codes, float *scales) {
    const unsigned at = blockIdx.x * 128 + threadIdx.x;
    float values[4];
    unsigned peak = 0;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        values[i] = __bfloat162float(w[at + i * 32]);
        // Absolute FP32 bit patterns order NaNs above infinity, as needed for amax.
        peak = max(peak, __float_as_uint(values[i]) & 0x7fffffffu);
    }
    const float amax = __uint_as_float(__reduce_max_sync(0xffffffffu, peak));
    // PyTorch CUDA divides by a host scalar via its FP32 reciprocal. Division
    // by the scale tensor below is a correctly rounded FP32 division.
    const float scale = (amax < 1e-12f ? 1e-12f : amax) * (1.0f / 127.0f);
    if (threadIdx.x == 0) scales[blockIdx.x] = scale;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const float q = __fdiv_rn(values[i], scale);
        codes[at + i * 32] = isnan(q) ? 0 : max(-127, min(127, __float2int_rn(q)));
    }
}

// Each warp computes 32 x 32. A holds BF16 pairs, B converts signed pairs
// exactly to BF16 in registers. Only the completed 128-wide dot is scaled.
extern "C" __global__ void gemma_w8a16_mm(const unsigned *x, const char2 *codes, const float *scales,
                                          unsigned *out, unsigned m, unsigned n, unsigned k) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned row = blockIdx.y * 64 + (warp / 2) * 32 + lane / 4;
    const unsigned col = blockIdx.x * 64 + (warp % 2) * 32;
    const unsigned pair = lane % 4, groups = k / 128;
    const unsigned out_col = col + pair * 2;
    float acc[2][4][4] = {};
    for (unsigned group = 0; group < groups; ++group) {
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
                const unsigned at = (col + j * 8 + lane / 4) * (k / 2) + p;
                const char2 lo = codes[at], hi = codes[at + 4];
                const uint2 b = make_uint2(u1_pair(lo.x, lo.y), u1_pair(hi.x, hi.y));
                u1_mma(dot[0][j], a[0], b);
                u1_mma(dot[1][j], a[1], b);
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
#pragma unroll
            for (unsigned e = 0; e < 4; ++e) {
                const unsigned c = out_col + j * 8 + e % 2;
                const float s = scales[c * groups + group];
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
