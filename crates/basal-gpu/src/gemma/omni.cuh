// Same arguments and [batch * heads, dim, tokens] output as gemma_attention_pack_bf16_f32
// with transpose enabled. For full tiles, coalesce both BF16 reads and FP32 writes.
extern "C" __global__ void omni_pack_keys(const __nv_bfloat16 *x, float *out, unsigned tokens,
                                          unsigned source_heads, unsigned heads, unsigned dim,
                                          unsigned /*total*/, unsigned /*transpose*/) {
    const unsigned matrix = blockIdx.x;
    const unsigned batch = matrix / heads;
    const unsigned source_head = (matrix % heads) / (heads / source_heads);
    const unsigned feature = blockIdx.y * 32;
    const unsigned token = blockIdx.z * 32;
    const unsigned lane = threadIdx.x;
    __shared__ float tile[32][33];  // Pad to avoid bank conflicts on transposed reads.
#pragma unroll
    for (unsigned j = 0; j < 32; j += 8) {
        const unsigned i = threadIdx.y + j;
        const unsigned row = (batch * tokens + token + i) * source_heads + source_head;
        tile[i][lane] = to_f(x[row * dim + feature + lane]);
    }
    __syncthreads();
#pragma unroll
    for (unsigned j = 0; j < 32; j += 8) {
        const unsigned i = threadIdx.y + j;
        out[(matrix * dim + feature + i) * tokens + token + lane] = tile[lane][i];
    }
}

// FP32 warp reduction for short Gemma rows. Each lane accumulates strided
// columns before the XOR tree. Divide directly (no rounded reciprocal).
extern "C" __global__ void omni_softmax(const float *scores, float *out, unsigned n, unsigned causal) {
    unsigned row = blockIdx.x;
    unsigned lane = threadIdx.x;
    unsigned limit = causal ? row % n + 1 : n;
    unsigned base = row * n;
    float values[8];
    float maximum = -INFINITY;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        unsigned j = lane + i * 32;
        values[i] = j < limit ? scores[base + j] : -INFINITY;
        maximum = fmaxf(maximum, values[i]);
    }
    for (int step = 16; step; step /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, step));
    float sum = 0;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    for (int step = 16; step; step /= 2)
        sum += __shfl_xor_sync(0xffffffffu, sum, step);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        unsigned j = lane + i * 32;
        if (j < n) out[base + j] = values[i] / sum;
    }
}

// FP32 mean of BF16 squares. Combine four independent sums per thread, then
// reduce larger blocks to one warp before the final XOR tree.
// All supported widths are multiples of 128. Round only after applying the weight.
extern "C" __global__ void omni_norm(const __nv_bfloat16 *x, const __nv_bfloat16 *w,
                                      __nv_bfloat16 *out, unsigned width, float eps) {
    const unsigned row = blockIdx.x;
    const unsigned base = row * width;
    float sums[4] = {};
    for (unsigned j = threadIdx.x * 4; j < width; j += 4 * blockDim.x) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = to_f(x[base + j + i]);
            sums[i] += v * v;
        }
    }
    float sum = sums[0] + sums[1] + sums[2] + sums[3];
    __shared__ float partial[512];
    if (blockDim.x > 32) {
        partial[threadIdx.x] = sum;
        for (int step = blockDim.x / 2; step >= 32; step /= 2) {
            __syncthreads();
            if (threadIdx.x < step) {
                sum += partial[threadIdx.x + step];
                partial[threadIdx.x] = sum;
            }
        }
        if (threadIdx.x >= 32) return;
    }
    for (int step = 16; step; step /= 2)
        sum += __shfl_xor_sync(0xffffffffu, sum, step);
    const float inv = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.f / width), eps));
    for (unsigned j = threadIdx.x; j < width; j += 32)
        out[base + j] = __float2bfloat16_rn(to_f(x[base + j]) * inv * to_f(w[j]));
}
