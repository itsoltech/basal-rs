// Gemma Expert Compact. Include after block_reduce in kernels.cu.
// Follow the SM89 BF16 reduction in Basal 3.0.6 varloop_kernels._gemma4_rms_k.
// Each thread owns a full pack. At width 2816 the first 96 threads own a second pack at +2048.
template <unsigned Width, unsigned Pack>
__device__ __forceinline__ void gemma_compact_norm_row(const __nv_bfloat16 *x, const __nv_bfloat16 *w,
                                                       __nv_bfloat16 *y, float eps) {
    constexpr unsigned count = Width == 2816 ? 2 * Pack : Pack;
    const size_t row = (size_t)blockIdx.x * Width;
    const auto pack_start = [](unsigned i) { return (threadIdx.x + (i / Pack) * blockDim.x) * Pack; };
    float values[count];
#pragma unroll
    for (unsigned i = 0; i < count; ++i) {
        const unsigned start = pack_start(i);
        values[i] = start < Width ? to_f(x[row + start + i % Pack]) : 0.f;
    }

    // Triton's PTX starts with the second square, then accumulates 0, 2, 3, ...
    float sum = __fmul_rn(values[1], values[1]);
    sum = __fmaf_rn(values[0], values[0], sum);
#pragma unroll
    for (unsigned i = 2; i < count; ++i) sum = __fmaf_rn(values[i], values[i], sum);

    // XOR reduction over lanes, then 4 or 8 warp sums. The extra high lanes add zeros.
    __shared__ float partial[8];
    sum = block_reduce<false>(sum, partial);
    // Keep Triton's division and reciprocal square root under nvcc's default math flags.
    float mean, inv;
    asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(sum), "f"(float(Width)));
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(__fadd_rn(mean, eps)));
#pragma unroll
    for (unsigned i = 0; i < count; ++i) {
        const unsigned start = pack_start(i);
        if (start >= Width) continue;
        const unsigned col = start + i % Pack;
        float value = values[i] * inv;
        value *= to_f(w[col]);
        y[row + col] = __float2bfloat16_rn(value);
    }
}

// One CTA per contiguous row, 128 threads for 256/512 and 256 threads for 2816.
extern "C" __global__ void gemma_compact_norm(const __nv_bfloat16 *x, const __nv_bfloat16 *w,
                                              __nv_bfloat16 *y, unsigned width, float eps) {
    if (width == 256)
        gemma_compact_norm_row<256, 2>(x, w, y, eps);
    else if (width == 512)
        gemma_compact_norm_row<512, 4>(x, w, y, eps);
    else if (width == 2816)
        gemma_compact_norm_row<2816, 8>(x, w, y, eps);
}
