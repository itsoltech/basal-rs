// Fused element-wise kernels of the basal-1.0 forward, CUDA port of kernels.metal (same rounding points: a linear
// layer output is rounded to the storage type once its bias is added, activations are rounded per op). Built to PTX
// by build.rs with nvcc (no fast math), loaded through candle's custom module cache.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

template <typename T> __device__ __forceinline__ float to_f(T v);
template <> __device__ __forceinline__ float to_f<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T> __device__ __forceinline__ T from_f(float v);
template <> __device__ __forceinline__ float from_f<float>(float v) { return v; }
template <> __device__ __forceinline__ __half from_f<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// round through T
template <typename T> __device__ __forceinline__ float rt(float v) { return to_f<T>(from_f<T>(v)); }

// Qwen3.5 reference recurrence, Dk = Dv = 128. One warp owns Values independent
// value columns and four key rows per lane. Values=2 reuses Q/K loads while
// keeping each column's arithmetic and reduction tree unchanged. Keep state in
// registers across the chunk; never mutate the input (a sibling may own the
// same snapshot). CUDA-only state is [head,value,key], so a warp loads/stores
// consecutive keys with coalesced transactions. The reduction is Candle
// fast_sum's 128-element halving tree: 64, 32, 16, 8, 4, 2, 1. Explicit rounded
// operations prevent contraction of the separate reference multiplies/adds into
// FMA.
template <unsigned Values>
__device__ void qwen35_recurrent(const float *qkv, const float *gates,
                                 const float *initial, float *out,
                                 unsigned tokens, unsigned heads) {
  const unsigned lane = threadIdx.x & 31;
  const unsigned first_value = (blockIdx.y * 4 + threadIdx.x / 32) * Values;
  const unsigned head = blockIdx.x;
  const size_t plane = (size_t)tokens * heads * 128;
  const size_t state_base = ((size_t)head * 128 + first_value) * 128;
  float state[Values][4];
#pragma unroll
  for (unsigned v = 0; v < Values; ++v)
#pragma unroll
    for (unsigned r = 0; r < 4; ++r)
      state[v][r] = initial[state_base + v * 128 + lane + 32 * r];
  for (unsigned t = 0; t < tokens; ++t) {
    const size_t base = ((size_t)t * heads + head) * 128;
    const float decay = gates[(size_t)t * heads + head];
    float key[4], query[4];
#pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
      key[r] = qkv[plane + base + lane + 32 * r];
      query[r] = qkv[base + lane + 32 * r];
    }
#pragma unroll
    for (unsigned v = 0; v < Values; ++v) {
      float products[4];
#pragma unroll
      for (unsigned r = 0; r < 4; ++r) {
        state[v][r] = __fmul_rn(state[v][r], decay);
        products[r] = __fmul_rn(state[v][r], key[r]);
      }
      float memory = __fadd_rn(__fadd_rn(products[0], products[2]),
                               __fadd_rn(products[1], products[3]));
#pragma unroll
      for (int step = 16; step > 0; step >>= 1)
        memory = __fadd_rn(memory, __shfl_down_sync(0xffffffff, memory, step));
      memory = __shfl_sync(0xffffffff, memory, 0);
      const float beta =
          gates[(size_t)tokens * heads + (size_t)t * heads + head];
      const float delta = __fmul_rn(
          __fsub_rn(qkv[2 * plane + base + first_value + v], memory), beta);
#pragma unroll
      for (unsigned r = 0; r < 4; ++r) {
        state[v][r] = __fadd_rn(state[v][r], __fmul_rn(key[r], delta));
        products[r] = __fmul_rn(state[v][r], query[r]);
      }
      float result = __fadd_rn(__fadd_rn(products[0], products[2]),
                               __fadd_rn(products[1], products[3]));
#pragma unroll
      for (int step = 16; step > 0; step >>= 1)
        result = __fadd_rn(result, __shfl_down_sync(0xffffffff, result, step));
      if (lane == 0)
        out[base + first_value + v] = result;
    }
  }
#pragma unroll
  for (unsigned v = 0; v < Values; ++v)
#pragma unroll
    for (unsigned r = 0; r < 4; ++r)
      out[plane + state_base + v * 128 + lane + 32 * r] = state[v][r];
}

extern "C" __global__ void
qwen35_recurrent_f32(const float *qkv, const float *gates, const float *initial,
                     float *out, unsigned tokens, unsigned heads) {
  qwen35_recurrent<1>(qkv, gates, initial, out, tokens, heads);
}
extern "C" __global__ void
qwen35_recurrent_wide_f32(const float *qkv, const float *gates,
                          const float *initial, float *out, unsigned tokens,
                          unsigned heads) {
  qwen35_recurrent<2>(qkv, gates, initial, out, tokens, heads);
}

// Reorder independent attention matrices, expand GQA heads and widen FP16 or BF16 to FP32.
template <typename T>
__device__ void gemma_attention_pack(const T *x, float *out, unsigned tokens,
                                     unsigned source_heads, unsigned heads, unsigned dim,
                                     unsigned total, unsigned transpose) {
  const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= total)
    return;
  const unsigned feature = transpose ? (id / tokens) % dim : id % dim;
  const unsigned token = transpose ? id % tokens : (id / dim) % tokens;
  const unsigned head = (id / (tokens * dim)) % heads;
  const unsigned batch = id / (tokens * dim * heads);
  const unsigned source_head = head / (heads / source_heads);
  const unsigned source =
      ((batch * tokens + token) * source_heads + source_head) * dim + feature;
  out[id] = to_f(x[source]);
}

extern "C" __global__ void
gemma_attention_pack_f32(const __half *x, float *out, unsigned tokens,
                         unsigned source_heads, unsigned heads, unsigned dim,
                         unsigned total, unsigned transpose) {
  gemma_attention_pack(x, out, tokens, source_heads, heads, dim, total, transpose);
}

extern "C" __global__ void
gemma_attention_pack_bf16_f32(const __nv_bfloat16 *x, float *out, unsigned tokens,
                              unsigned source_heads, unsigned heads, unsigned dim,
                              unsigned total, unsigned transpose) {
  gemma_attention_pack(x, out, tokens, source_heads, heads, dim, total, transpose);
}

// Qwen zero-centered RMSNorm. Match Candle's fast_sum halving tree and separate FP32 rounding points.
template <typename T>
__device__ void qwen35_norm(const T *x, const float *w, T *out, unsigned width, float eps, float power) {
    __shared__ float sums[1024];
    const unsigned tid = threadIdx.x;
    const size_t base = (size_t)blockIdx.x * width;
    float sum = 0.0f;
    for (unsigned j = tid; j < width; j += blockDim.x) sum = __fadd_rn(sum, __fmul_rn(to_f(x[base + j]), to_f(x[base + j])));
    sums[tid] = sum;
    for (unsigned step = blockDim.x / 2; step; step >>= 1) {
        __syncthreads();
        if (tid < step) sums[tid] = __fadd_rn(sums[tid], sums[tid + step]);
    }
    __syncthreads();
    const float mean = __fmul_rn(sums[0], 1.0f / width);
    const float scale = powf(__fadd_rn(mean, eps), power);
    for (unsigned j = tid; j < width; j += blockDim.x)
        out[base + j] = from_f<T>(__fmul_rn(__fmul_rn(to_f(x[base + j]), scale), __fadd_rn(1.0f, w[j])));
}
#define QWEN35_NORM(T, S) \
extern "C" __global__ void qwen35_norm_##S(const T *x, const float *w, T *out, unsigned width, float eps, float power) { \
    qwen35_norm(x, w, out, width, eps, power); \
}
QWEN35_NORM(float, f32)
QWEN35_NORM(__half, f16)
QWEN35_NORM(__nv_bfloat16, bf16)

// Four-tap causal convolution, with the model-type store before SiLU and its type-specific intermediates.
template <typename T>
__device__ void qwen35_conv(const T *all, const float *w, T *out, unsigned channels, unsigned total) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    const unsigned col = id % channels;
    float sum = 0.0f;
#pragma unroll
    for (unsigned tap = 0; tap < 4; ++tap) sum = __fadd_rn(sum, __fmul_rn(to_f(all[id + tap * channels]), w[col * 4 + tap]));
    const T x = from_f<T>(sum);
    const T e = from_f<T>(expf(-to_f(x)));
    out[id] = x / (from_f<T>(1.0f) + e);
}
#define QWEN35_CONV(T, S) \
extern "C" __global__ void qwen35_conv_##S(const T *all, const float *w, T *out, unsigned channels, unsigned total) { \
    qwen35_conv(all, w, out, channels, total); \
}
QWEN35_CONV(float, f32)
QWEN35_CONV(__half, f16)
QWEN35_CONV(__nv_bfloat16, bf16)

// Q/K L2 normalization and scalar DeltaNet gates. Equal key/value head counts, head dimension 128.
template <typename T>
__device__ void qwen35_prepare(const T *mixed, const T *ab, const float *params, float *out,
                              unsigned tokens, unsigned heads, float power) {
    __shared__ float qs[128], ks[128];
    const unsigned j = threadIdx.x, h = blockIdx.x % heads, t = blockIdx.x / heads;
    const size_t plane = (size_t)tokens * heads * 128;
    const size_t base = ((size_t)t * heads + h) * 128;
    const size_t input = (size_t)t * heads * 3 * 128 + h * 128 + j;
    const float q = to_f(mixed[input]), k = to_f(mixed[input + heads * 128]);
    qs[j] = __fmul_rn(q, q); ks[j] = __fmul_rn(k, k);
    for (unsigned step = 64; step; step >>= 1) {
        __syncthreads();
        if (j < step) {
            qs[j] = __fadd_rn(qs[j], qs[j + step]);
            ks[j] = __fadd_rn(ks[j], ks[j + step]);
        }
    }
    __syncthreads();
    out[base + j] = __fmul_rn(__fmul_rn(q, powf(__fadd_rn(qs[0], 1e-6f), power)), 0.08838834764831845f);
    out[plane + base + j] = __fmul_rn(k, powf(__fadd_rn(ks[0], 1e-6f), power));
    out[2 * plane + base + j] = to_f(mixed[input + 2 * heads * 128]);
    if (j == 0) {
        const unsigned nh = tokens * heads;
        const float a = __fadd_rn(to_f(ab[t * heads + h]), params[heads + h]);
        const float sp = __fadd_rn(fmaxf(a, 0.0f), logf(__fadd_rn(expf(-fabsf(a)), 1.0f)));
        out[3 * plane + t * heads + h] = expf(-__fmul_rn(sp, expf(params[h])));
        const T b = ab[nh + t * heads + h];
        const T denom = from_f<T>(1.0f) + from_f<T>(expf(-to_f(b)));
        out[3 * plane + nh + t * heads + h] = to_f(from_f<T>(1.0f) / denom);
    }
}
#define QWEN35_PREPARE(T, S) \
extern "C" __global__ void qwen35_prepare_##S(const T *mixed, const T *ab, const float *params, float *out, unsigned tokens, unsigned heads, float power) { \
    qwen35_prepare(mixed, ab, params, out, tokens, heads, power); \
}
QWEN35_PREPARE(float, f32)
QWEN35_PREPARE(__half, f16)
QWEN35_PREPARE(__nv_bfloat16, bf16)

template <typename T>
__device__ void qwen35_gated_norm(const T *x, const T *z, const float *w, T *out, unsigned width, float eps, float power) {
    __shared__ float sums[256];
    const unsigned j = threadIdx.x;
    const size_t base = (size_t)blockIdx.x * width;
    const float value = j < width ? to_f(x[base + j]) : 0.0f;
    sums[j] = __fmul_rn(value, value);
    for (unsigned step = blockDim.x / 2; step; step >>= 1) {
        __syncthreads();
        if (j < step) sums[j] = __fadd_rn(sums[j], sums[j + step]);
    }
    __syncthreads();
    if (j < width) {
        const float scale = powf(__fadd_rn(__fmul_rn(sums[0], 1.0f / width), eps), power);
        const float normalized = rt<T>(__fmul_rn(value, scale));
        const float gate = to_f(z[base + j]);
        const float silu = gate / __fadd_rn(1.0f, expf(-gate));
        out[base + j] = from_f<T>(__fmul_rn(__fmul_rn(normalized, w[j]), silu));
    }
}
#define QWEN35_GATED_NORM(T, S) \
extern "C" __global__ void qwen35_gated_norm_##S(const T *x, const T *z, const float *w, T *out, unsigned width, float eps, float power) { \
    qwen35_gated_norm(x, z, w, out, width, eps, power); \
}
QWEN35_GATED_NORM(float, f32)
QWEN35_GATED_NORM(__half, f16)
QWEN35_GATED_NORM(__nv_bfloat16, bf16)

template <typename T>
__device__ void qwen35_swiglu(const T *gu, T *out, unsigned width, unsigned total) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    const unsigned input = (id / width) * 2 * width + id % width;
    const T gate = gu[input];
    const T silu = gate / (from_f<T>(1.0f) + from_f<T>(expf(-to_f(gate))));
    out[id] = silu * gu[input + width];
}
#define QWEN35_SWIGLU(T, S) \
extern "C" __global__ void qwen35_swiglu_##S(const T *gu, T *out, unsigned width, unsigned total) { \
    qwen35_swiglu(gu, out, width, total); \
}
QWEN35_SWIGLU(float, f32)
QWEN35_SWIGLU(__half, f16)
QWEN35_SWIGLU(__nv_bfloat16, bf16)

// Qwen full attention, D=256: one warp per (query,head), FP32 online softmax and accumulation in absolute key
// order. A query's arithmetic never depends on the chunk size or on later keys, allowing immutable prefix forks.
template <typename T>
__device__ void qwen35_attention(const T *q, const T *k, const T *v, T *out,
                                unsigned tokens, unsigned total, unsigned heads, unsigned kv_heads, unsigned start) {
    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned lane = threadIdx.x & 31;
    if (warp >= tokens * heads) return;
    const unsigned head = warp % heads, token = warp / heads;
    const unsigned kv = head / (heads / kv_heads);
    float query[8], result[8] = {};
#pragma unroll
    for (unsigned r = 0; r < 8; ++r) query[r] = to_f(q[((size_t)head * tokens + token) * 256 + lane + 32 * r]);
    float maximum = -INFINITY, denominator = 0.0f;
    for (unsigned key = 0; key <= start + token; ++key) {
        const size_t base = ((size_t)kv * total + key) * 256;
        float score = 0.0f;
#pragma unroll
        for (unsigned r = 0; r < 8; ++r) score = __fadd_rn(score, __fmul_rn(query[r], to_f(k[base + lane + 32 * r])));
#pragma unroll
        for (int step = 16; step; step >>= 1) score = __fadd_rn(score, __shfl_xor_sync(0xffffffff, score, step));
        score *= 0.0625f;
        const float next = fmaxf(maximum, score);
        const float alpha = expf(maximum - next), beta = expf(score - next);
        denominator = __fadd_rn(__fmul_rn(denominator, alpha), beta);
#pragma unroll
        for (unsigned r = 0; r < 8; ++r)
            result[r] = __fadd_rn(__fmul_rn(result[r], alpha), __fmul_rn(beta, to_f(v[base + lane + 32 * r])));
        maximum = next;
    }
#pragma unroll
    for (unsigned r = 0; r < 8; ++r) out[(size_t)warp * 256 + lane + 32 * r] = from_f<T>(result[r] / denominator);
}
#define QWEN35_ATTENTION(T, S) \
extern "C" __global__ void qwen35_attention_##S(const T *q, const T *k, const T *v, T *out, unsigned tokens, unsigned total, unsigned heads, unsigned kv_heads, unsigned start) { \
    qwen35_attention(q, k, v, out, tokens, total, heads, kv_heads, start); \
}
QWEN35_ATTENTION(__half, f16)
QWEN35_ATTENTION(__nv_bfloat16, bf16)

// X[B,N,H,D], cos/sin[1,N,1,D]. Keep the FP16 store after each multiply,
// then add the two rounded products, as in Gemma's separate Candle operations.
extern "C" __global__ void gemma_rope_f16(const __half *x, const __half *cos, const __half *sin, __half *out,
                                          unsigned tokens, unsigned heads, unsigned dim, unsigned total) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    const unsigned feature = id % dim;
    const unsigned half = dim / 2;
    const unsigned paired = id - feature + (feature < half ? feature + half : feature - half);
    const unsigned angle = ((id / dim / heads) % tokens) * dim + feature;
    const float rotated = feature < half ? -to_f(x[paired]) : to_f(x[paired]);
    const float a = rt<__half>(__fmul_rn(to_f(x[id]), to_f(cos[angle])));
    const float b = rt<__half>(__fmul_rn(rotated, to_f(sin[angle])));
    out[id] = from_f<__half>(__fadd_rn(a, b));
}

extern "C" __global__ void gemma_scale_f16(const __half *x, const __half *scale, __half *out, unsigned total) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < total) out[id] = from_f<__half>(__fmul_rn(to_f(x[id]), to_f(scale[0])));
}

// Candle's BF16 rotate-half uses two separately rounded BF16 products before the BF16 add.
extern "C" __global__ void gemma_rope_bf16(const __nv_bfloat16 *x, const __nv_bfloat16 *cos,
                                           const __nv_bfloat16 *sin, __nv_bfloat16 *out,
                                           unsigned tokens, unsigned heads, unsigned dim, unsigned total) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    const unsigned feature = id % dim;
    const unsigned half = dim / 2;
    const unsigned paired = id - feature + (feature < half ? feature + half : feature - half);
    const unsigned angle = ((id / dim / heads) % tokens) * dim + feature;
    const __nv_bfloat16 rotated = feature < half ? -x[paired] : x[paired];
    const __nv_bfloat16 a = __hmul_rn(x[id], cos[angle]);
    const __nv_bfloat16 b = __hmul_rn(rotated, sin[angle]);
    out[id] = __hadd_rn(a, b);
}

extern "C" __global__ void gemma_scale_bf16(const __nv_bfloat16 *x, const __nv_bfloat16 *scale,
                                            __nv_bfloat16 *out, unsigned total) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < total) out[id] = x[id] * scale[0];
}

// Candle 0.11.0 gelu_fwd (Apache-2.0): the same half intermediates and tanh conversion.
// The product with up is rounded only after the GELU result has been rounded to half.
extern "C" __global__ void gemma_gelu_mul_f16(const __half *gate, const __half *up, __half *out, unsigned total) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    const __half x = gate[id];
    const __half square = x * x;
    const __half cube = square * x;
    const __half alpha = x + static_cast<__half>(0.044715) * cube;
    const __half argument = static_cast<__half>(0.7978845608028654) * alpha;
    const __half t = __float2half(tanhf(__half2float(argument)));
    const __half gelu = static_cast<__half>(0.5) * x * (static_cast<__half>(1.0) + t);
    out[id] = gelu * up[id];
}

// Cortex and Omni 2 use Candle 0.11.0 gelu_fwd<float> (Apache-2.0).
// Allow the same FP32 contraction in alpha, then round GELU before the product.
template <typename T>
__device__ void gemma_gelu_mul_f32(const T *gate, const T *up, T *out, unsigned total) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    const float x = to_f(gate[id]);
    const float square = x * x;
    const float cube = square * x;
    const float alpha = x + 0.044715f * cube;
    const float t = tanhf(0.7978845608028654f * alpha);
    const T gelu = T(0.5f * x * (1.0f + t));
    out[id] = gelu * up[id];
}

extern "C" __global__ void gemma_gelu_mul_bf16(const __nv_bfloat16 *gate, const __nv_bfloat16 *up,
                                               __nv_bfloat16 *out, unsigned total) {
    gemma_gelu_mul_f32(gate, up, out, total);
}

extern "C" __global__ void gemma_gelu_mul_f32_f16(const __half *gate, const __half *up, __half *out, unsigned total) {
    gemma_gelu_mul_f32(gate, up, out, total);
}

// out[m, i] = T(silu(T(g + bg))) * T(u + bu), with gu = [M, 2I] = [gate | up] (fused projection without bias)
template <typename T>
__device__ void bias_silu_mul(const T *gu, const T *bias, T *out, unsigned I, unsigned total) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    unsigned m = id / I, i = id - m * I;
    float g = rt<T>(to_f(gu[(size_t)m * 2 * I + i]) + to_f(bias[i]));
    float u = rt<T>(to_f(gu[(size_t)m * 2 * I + I + i]) + to_f(bias[I + i]));
    float s = rt<T>(g / (1.0f + expf(-g)));
    out[id] = from_f<T>(s * u);
}

// bias_silu_mul for 2-byte T, 8 consecutive outputs per thread with 16-byte loads and stores (I % 8 == 0, 16-byte
// aligned operands); the same arithmetic per element, so the same results
template <typename T>
__device__ void bias_silu_mul8(const T *gu, const T *bias, T *out, unsigned I, unsigned total8) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total8) return;
    unsigned I8 = I / 8;
    unsigned m = id / I8, i = (id - m * I8) * 8;
    uint4 gv = *reinterpret_cast<const uint4 *>(gu + (size_t)m * 2 * I + i);
    uint4 uv = *reinterpret_cast<const uint4 *>(gu + (size_t)m * 2 * I + I + i);
    uint4 bgv = *reinterpret_cast<const uint4 *>(bias + i);
    uint4 buv = *reinterpret_cast<const uint4 *>(bias + I + i);
    const T *g8 = reinterpret_cast<const T *>(&gv), *u8 = reinterpret_cast<const T *>(&uv);
    const T *bg8 = reinterpret_cast<const T *>(&bgv), *bu8 = reinterpret_cast<const T *>(&buv);
    uint4 ov;
    T *o8 = reinterpret_cast<T *>(&ov);
#pragma unroll
    for (int e = 0; e < 8; e++) {
        float g = rt<T>(to_f(g8[e]) + to_f(bg8[e]));
        float u = rt<T>(to_f(u8[e]) + to_f(bu8[e]));
        float s = rt<T>(g / (1.0f + expf(-g)));
        o8[e] = from_f<T>(s * u);
    }
    *reinterpret_cast<uint4 *>(out + (size_t)m * I + i) = ov;
}

// out = T(x + T(y + b)): residual add of a linear output whose bias is still to be added
template <typename T>
__device__ void bias_residual(const T *x, const T *y, const T *b, T *out, unsigned H, unsigned total) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    out[id] = from_f<T>(to_f(x[id]) + rt<T>(to_f(y[id]) + to_f(b[id % H])));
}

// out = [2, M, H]: out[0] = T(x + T(y + b)) as bias_residual, out[1] = RMSNorm(out[0]) * alpha with the arithmetic and
// summation order of candle's rmsnorm kernel (one block of blockDim.x threads per row, blockDim.x = 32 for H < 1024
// else 1024, strided partial sums, xor warp reduction, then over the warps), so both outputs are bitwise those of the
// two separate kernels. One block per row.
__device__ __forceinline__ float warp_sum_xor(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xffffffff, v, mask, 32);
    return v;
}
template <typename T, bool KEEP = false>
__device__ void residual_rmsnorm(const T *x, const T *y, const T *b, const T *alpha, T *out, unsigned H, unsigned M,
                                 float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int bs = blockDim.x;
    const int ncols = H;
    T *xo = out + (size_t)row * H;
    T *no = out + (size_t)M * H + (size_t)row * H;
    // KEEP is launched only with 1024 threads and 1024 <= H <= 8192. The per-thread values preserve the
    // storage-type rounding and the original reduction order, avoiding a second read of the residual output.
    T values[8];
    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += bs) {
        size_t i = (size_t)row * H + col;
        T v = from_f<T>(to_f(x[i]) + rt<T>(to_f(y[i]) + to_f(b[col])));
        xo[col] = v;
        if constexpr (KEEP) values[col / bs] = v;
        const float xi = to_f(v);
        tmp += xi * xi;
    }
    tmp = warp_sum_xor(tmp);
    if (bs > 32) {
        __shared__ float s_sum[32];
        int warp_id = tid / 32;
        int lane_id = tid % 32;
        if (lane_id == 0) s_sum[warp_id] = tmp;
        __syncthreads();
        tmp = s_sum[lane_id];
        tmp = warp_sum_xor(tmp);
    }
    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);
    for (int col = tid; col < ncols; col += bs) {
        float a = to_f(alpha[col]);
        T v = KEEP ? values[col / bs] : xo[col];
        no[col] = from_f<T>(scale * to_f(v) * a);
    }
}

// qkv = [B*L, (NH + 2*NKV) * HD] projection without bias. Adds the bias (rounded to T), applies rotate-half RoPE to q
// and k in f32 with cs = [2, B, L, HD/2] (cos, sin) and writes f32 heads:
//   out = [q: B, NH, L, HD | k: B, NKV, L, HD | v: B, NKV, L, HD]
// hl (tensor-core attention, flags & QR_HILO): K and V also as f16 hi / lo planes [K hi | K lo | V hi | V lo] of
// B*NKV*L*HD each, hi = f16(x), lo = f16(x - hi) as in split_hilo_f32; QR_VLO: also the V lo plane (zero for an f16
// forward, where the attention skips it); QR_NO_KV32: K and V only in hl, not in out (no prefix capture).
#define QR_HILO 1u
#define QR_VLO 2u
#define QR_NO_KV32 4u
template <typename T>
__device__ void qkv_rope(const T *qkv, const T *bias, const float *cs, float *out, unsigned B, unsigned L,
                         unsigned NH, unsigned NKV, unsigned HD, __half *hl, unsigned flags) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned hd2 = HD / 2;
    unsigned heads = NH + 2 * NKV;
    if (id >= B * L * heads * hd2) return;
    unsigned d = id % hd2;
    unsigned t = id / hd2;
    unsigned j = t % heads;
    t /= heads;
    unsigned l = t % L;
    unsigned b = t / L;
    size_t row = (size_t)(b * L + l) * heads * HD;
    unsigned col = j * HD;
    float x1 = rt<T>(to_f(qkv[row + col + d]) + to_f(bias[col + d]));
    float x2 = rt<T>(to_f(qkv[row + col + d + hd2]) + to_f(bias[col + d + hd2]));
    float y1 = x1, y2 = x2;
    if (j < NH + NKV) {
        unsigned ci = (b * L + l) * hd2 + d;
        float c = cs[ci], s = cs[B * L * hd2 + ci];
        y1 = x1 * c - x2 * s;
        y2 = x2 * c + x1 * s;
    }
    size_t base;
    unsigned hh, nh;
    if (j < NH) {
        base = 0; hh = j; nh = NH;
    } else if (j < NH + NKV) {
        base = (size_t)B * NH * L * HD; hh = j - NH; nh = NKV;
    } else {
        base = (size_t)B * (NH + NKV) * L * HD; hh = j - NH - NKV; nh = NKV;
    }
    size_t o = base + ((size_t)(b * nh + hh) * L + l) * HD + d;
    if (j < NH || !(flags & QR_NO_KV32)) {
        out[o] = y1;
        out[o + hd2] = y2;
    }
    if (j >= NH && (flags & QR_HILO)) {
        const size_t nk = (size_t)B * NKV * L * HD, i = o - (size_t)B * NH * L * HD;  // i: index in [K | V]
        const bool isv = i >= nk;
        __half *hi = hl + (isv ? nk + i : i);  // K hi at i, V hi at 2 nk + (i - nk); lo planes nk further
        __half h1 = __float2half_rn(y1), h2 = __float2half_rn(y2);
        hi[0] = h1;
        hi[hd2] = h2;
        if (!isv || (flags & QR_VLO)) {
            hi[nk] = __float2half_rn(y1 - __half2float(h1));
            hi[nk + hd2] = __float2half_rn(y2 - __half2float(h2));
        }
    }
}

// [B, NH, L, HD] f32 attention output -> [B*L, NH*HD] in T
template <typename T>
__device__ void merge_heads(const float *in, T *out, unsigned B, unsigned L, unsigned NH, unsigned HD) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= B * L * NH * HD) return;
    unsigned d = id % HD;
    unsigned t = id / HD;
    unsigned h = t % NH;
    t /= NH;
    unsigned l = t % L;
    unsigned b = t / L;
    out[id] = from_f<T>(in[((size_t)(b * NH + h) * L + l) * HD + d]);
}

#define INSTANTIATE(T, S)                                                                                         \
    extern "C" __global__ void bias_silu_mul_##S(const T *gu, const T *bias, T *out, unsigned I, unsigned total) { \
        bias_silu_mul<T>(gu, bias, out, I, total);                                                                 \
    }                                                                                                              \
    extern "C" __global__ void bias_residual_##S(const T *x, const T *y, const T *b, T *out, unsigned H,           \
                                                 unsigned total) {                                                 \
        bias_residual<T>(x, y, b, out, H, total);                                                                  \
    }                                                                                                              \
    extern "C" __global__ void residual_rmsnorm_##S(const T *x, const T *y, const T *b, const T *alpha, T *out,   \
                                                    unsigned H, unsigned M, float eps) {                           \
        residual_rmsnorm<T>(x, y, b, alpha, out, H, M, eps);                                                       \
    }                                                                                                              \
    extern "C" __global__ void residual_rmsnorm_keep_##S(const T *x, const T *y, const T *b, const T *alpha,       \
                                                         T *out, unsigned H, unsigned M, float eps) {             \
        residual_rmsnorm<T, true>(x, y, b, alpha, out, H, M, eps);                                                 \
    }                                                                                                              \
    extern "C" __global__ void qkv_rope_##S(const T *qkv, const T *bias, const float *cs, float *out, unsigned B,  \
                                            unsigned L, unsigned NH, unsigned NKV, unsigned HD, __half *hl,        \
                                            unsigned flags) {                                                      \
        qkv_rope<T>(qkv, bias, cs, out, B, L, NH, NKV, HD, hl, flags);                                             \
    }                                                                                                              \
    extern "C" __global__ void merge_heads_##S(const float *in, T *out, unsigned B, unsigned L, unsigned NH,       \
                                               unsigned HD) {                                                      \
        merge_heads<T>(in, out, B, L, NH, HD);                                                                     \
    }

INSTANTIATE(float, f32)
INSTANTIATE(__half, f16)
INSTANTIATE(__nv_bfloat16, bf16)

#define INSTANTIATE_VEC8(T, S)                                                                                    \
    extern "C" __global__ void bias_silu_mul8_##S(const T *gu, const T *bias, T *out, unsigned I, unsigned total8) { \
        bias_silu_mul8<T>(gu, bias, out, I, total8);                                                               \
    }
INSTANTIATE_VEC8(__half, f16)
INSTANTIATE_VEC8(__nv_bfloat16, bf16)

// Attention softmax with the scale and the additive mask fused (f32): s = scores [R, LK] with R = heads * L rows in
// head-major order (row r is query position r % L), mask = [L, LK] shared by all heads. out = softmax(s * scale + mask)
// per row. One block per row.
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
template <bool MAX> __device__ float block_reduce(float v, float *red) {
    unsigned lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = MAX ? warp_max(v) : warp_sum(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    v = lane < nw ? red[lane] : (MAX ? -INFINITY : 0.0f);
    return MAX ? warp_max(v) : warp_sum(v);
}

extern "C" __global__ void masked_softmax_f32(const float *s, const float *mask, float *out, unsigned L, unsigned LK,
                                              float scale) {
    __shared__ float red[32];
    size_t row = blockIdx.x;
    const float *x = s + row * LK;
    const float *m = mask + (size_t)(row % L) * LK;
    float *y = out + row * LK;
    float mx = -INFINITY;
    for (unsigned j = threadIdx.x; j < LK; j += blockDim.x) mx = fmaxf(mx, x[j] * scale + m[j]);
    mx = block_reduce<true>(mx, red);
    float sum = 0.0f;
    for (unsigned j = threadIdx.x; j < LK; j += blockDim.x) {
        float e = expf(x[j] * scale + m[j] - mx);
        y[j] = e;
        sum += e;
    }
    sum = block_reduce<false>(sum, red);
    float inv = 1.0f / sum;
    for (unsigned j = threadIdx.x; j < LK; j += blockDim.x) y[j] *= inv;
}

// Shared tiling of the f32 attention kernel below: ATT_BM query rows x ATT_BN keys per tile, 128 threads; each
// thread owns two query rows, computes 2 x 2 scores (keys cg, cg + 16) from float4 shared-memory reads and 2 x 8
// output columns (cg * 8 ..).
#define ATT_HD 128
#define ATT_BM 16
#define ATT_BN 32
#define ATT_THREADS 128
#define ATT_LD 132

// Letter readout: out[r, u] = sum_h hidden[r, h] * lm_head[ids[u], h] in f32, one warp per (r, u) with a fixed
// summation order (lane-strided partial sums, then a butterfly), so a row's logits do not depend on how many rows or
// letters share the call. hidden in T, lm_head in bf16 (checkpoint).
template <typename T>
__device__ void letter_logits(const T *hidden, const __nv_bfloat16 *lm, const unsigned *ids, float *out, unsigned R,
                              unsigned U, unsigned H) {
    unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (warp >= R * U) return;
    unsigned r = warp / U, u = warp % U;
    const T *h = hidden + (size_t)r * H;
    const __nv_bfloat16 *w = lm + (size_t)ids[u] * H;
    float s = 0.0f;
    for (unsigned i = lane; i < H; i += 32) s = fmaf(to_f(h[i]), __bfloat162float(w[i]), s);
    s = warp_sum(s);
    if (lane == 0) out[warp] = s;
}

#define INSTANTIATE_READOUT(T, S)                                                                                  \
    extern "C" __global__ void letter_logits_##S(const T *hidden, const __nv_bfloat16 *lm, const unsigned *ids,     \
                                                 float *out, unsigned R, unsigned U, unsigned H) {                  \
        letter_logits<T>(hidden, lm, ids, out, R, U, H);                                                            \
    }
INSTANTIATE_READOUT(float, f32)
INSTANTIATE_READOUT(__half, f16)
INSTANTIATE_READOUT(__nv_bfloat16, bf16)

// Tree attention (f32, flash style), invariant to how questions are packed: the work unit is one block (node) of a
// packed row. Its keys are, in this order, the precomputed prefix (np keys, pk/pv = [NKV, np, HD]), the token ranges
// of its ancestor blocks from the root down and its own range (last range). Keys are tiled by their ordinal
// in that sequence, so a query's sums do not depend on what else shares the row or the forward: the same question
// asked alone, in a tree with other questions or with a cached state gives bitwise the same result. qkv / out as in
// attn_ragged_f32. Grid: x = sum over units of ceil(rep * q_len / ATT_BM), y = NKV.
#define TREE_MAXR 8
#define TREE_MAXU 128

// pk/pv: f32 prefix K/V [NKV, np, HD]; pkh/pvh: the same split into f16 hi / lo planes ([2][NKV, np, HD]), read by
// the tensor-core kernel
struct TreeUnit {
    unsigned long long pk, pv, pkh, pvh;
    unsigned np, q_off, q_len, tile0, nr, two_way;
    unsigned r_off[TREE_MAXR], r_len[TREE_MAXR];
};
struct TreeTable {
    TreeUnit u[TREE_MAXU];
    unsigned n, pad;
};

// Inclusive key ordinal within this unit, shared by the attention mask and tile pruning.
// A two-way unit is one whole prompt. Causal units read ancestors and their own block up to the query.
__device__ __forceinline__ unsigned tree_last_key(const TreeUnit &u, unsigned lk, unsigned row) {
    return u.two_way ? lk - 1 : lk - u.r_len[u.nr - 1] + row % u.q_len;
}

// unit of a thread block: the last unit whose first tile is <= x (binary search over tile0)
__device__ __forceinline__ unsigned tree_unit_of(const TreeTable &tab, unsigned x) {
    unsigned lo = 0, hi = tab.n - 1;
    while (lo < hi) {
        const unsigned mid = (lo + hi + 1) / 2;
        if (tab.u[mid].tile0 <= x) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

extern "C" __global__ void __launch_bounds__(ATT_THREADS)
    attn_tree_f32(const float *qkv, float *out, TreeTable tab, unsigned T, unsigned NH, unsigned NKV, float scale) {
    __shared__ __align__(16) float Qs[ATT_BM * ATT_LD];
    __shared__ __align__(16) float Ks[ATT_BN * ATT_LD];  // keys, then the probabilities P [ATT_BM][ATT_BN + 1]
    __shared__ __align__(16) float Vs[ATT_BN * ATT_HD];
    float *Ps = Ks;
    const unsigned tid = threadIdx.x, g = blockIdx.y, rep = NH / NKV;
    const TreeUnit &U = tab.u[tree_unit_of(tab, blockIdx.x)];
    const unsigned rows = rep * U.q_len, r0 = (blockIdx.x - U.tile0) * ATT_BM;
    unsigned lk = U.np;
    for (unsigned i = 0; i < U.nr; i++) lk += U.r_len[i];
    const float *q = qkv, *k = qkv + (size_t)NH * T * ATT_HD, *v = k + (size_t)NKV * T * ATT_HD;
    const float *pk = (const float *)U.pk, *pv = (const float *)U.pv;
    for (unsigned i = tid; i < ATT_BM * ATT_HD / 4; i += ATT_THREADS) {
        unsigned rr = i / (ATT_HD / 4), d4 = i % (ATT_HD / 4), r = r0 + rr;
        float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < rows)
            x = reinterpret_cast<const float4 *>(q + ((size_t)(g * rep + r / U.q_len) * T + U.q_off + r % U.q_len) *
                                                         ATT_HD)[d4];
        reinterpret_cast<float4 *>(Qs + rr * ATT_LD)[d4] = x;
    }
    const unsigned rg = tid / 16, cg = tid % 16, ra = 2 * rg;
    const unsigned rA = r0 + ra, rB = rA + 1;
    const bool ok[2] = {rA < rows, rB < rows};
    const unsigned lim[2] = {ok[0] ? tree_last_key(U, lk, rA) : 0, ok[1] ? tree_last_key(U, lk, rB) : 0};
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, acc[2][8];
#pragma unroll
    for (int c = 0; c < 8; c++) acc[0][c] = acc[1][c] = 0.f;
    for (unsigned j0 = 0; j0 < lk; j0 += ATT_BN) {
        // a tile beyond every row's last visible key contributes exactly 0 and is skipped
        bool vis = (ok[0] && j0 <= lim[0]) || (ok[1] && j0 <= lim[1]);
        if (!__syncthreads_or(vis)) break;
        for (unsigned i = tid; i < ATT_BN * ATT_HD / 4; i += ATT_THREADS) {
            unsigned jj = i / (ATT_HD / 4), d4 = i % (ATT_HD / 4), j = j0 + jj;
            float4 kk = make_float4(0.f, 0.f, 0.f, 0.f), vv = kk;
            if (j < U.np) {
                size_t o = ((size_t)g * U.np + j) * ATT_HD;
                kk = reinterpret_cast<const float4 *>(pk + o)[d4];
                vv = reinterpret_cast<const float4 *>(pv + o)[d4];
            } else if (j < lk) {
                unsigned jr = j - U.np, ri = 0;
                while (jr >= U.r_len[ri]) jr -= U.r_len[ri++];
                size_t o = ((size_t)g * T + U.r_off[ri] + jr) * ATT_HD;
                kk = reinterpret_cast<const float4 *>(k + o)[d4];
                vv = reinterpret_cast<const float4 *>(v + o)[d4];
            }
            reinterpret_cast<float4 *>(Ks + jj * ATT_LD)[d4] = kk;
            reinterpret_cast<float4 *>(Vs + jj * ATT_HD)[d4] = vv;
        }
        __syncthreads();
        float s00 = 0.f, s01 = 0.f, s10 = 0.f, s11 = 0.f;
        {
            const float4 *qa = reinterpret_cast<const float4 *>(Qs + ra * ATT_LD);
            const float4 *qb = reinterpret_cast<const float4 *>(Qs + (ra + 1) * ATT_LD);
            const float4 *k0 = reinterpret_cast<const float4 *>(Ks + cg * ATT_LD);
            const float4 *k1 = reinterpret_cast<const float4 *>(Ks + (cg + 16) * ATT_LD);
#pragma unroll 8
            for (int d4 = 0; d4 < ATT_HD / 4; d4++) {
                float4 a = qa[d4], b = qb[d4], x = k0[d4], y = k1[d4];
                s00 = fmaf(a.x, x.x, fmaf(a.y, x.y, fmaf(a.z, x.z, fmaf(a.w, x.w, s00))));
                s01 = fmaf(a.x, y.x, fmaf(a.y, y.y, fmaf(a.z, y.z, fmaf(a.w, y.w, s01))));
                s10 = fmaf(b.x, x.x, fmaf(b.y, x.y, fmaf(b.z, x.z, fmaf(b.w, x.w, s10))));
                s11 = fmaf(b.x, y.x, fmaf(b.y, y.y, fmaf(b.z, y.z, fmaf(b.w, y.w, s11))));
            }
        }
        const unsigned j0c = j0 + cg, j1c = j0 + cg + 16;
        float sc[2][2] = {{s00, s01}, {s10, s11}};
        float p[2][2];
#pragma unroll
        for (int a = 0; a < 2; a++) {
            float x0 = (ok[a] && j0c <= lim[a]) ? sc[a][0] * scale : -INFINITY;
            float x1 = (ok[a] && j1c <= lim[a]) ? sc[a][1] * scale : -INFINITY;
            float mt = fmaxf(x0, x1);
            for (int o = 8; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
            float mn = fmaxf(m[a], mt);
            p[a][0] = mn == -INFINITY ? 0.f : expf(x0 - mn);
            p[a][1] = mn == -INFINITY ? 0.f : expf(x1 - mn);
            float corr = m[a] == -INFINITY ? 0.f : expf(m[a] - mn);
            float rs = p[a][0] + p[a][1];
            for (int o = 8; o > 0; o >>= 1) rs += __shfl_xor_sync(0xffffffffu, rs, o);
            l[a] = l[a] * corr + rs;
#pragma unroll
            for (int c = 0; c < 8; c++) acc[a][c] *= corr;
            m[a] = mn;
        }
        __syncthreads();  // all scores read Ks; it now holds P
#pragma unroll
        for (int a = 0; a < 2; a++) {
            Ps[(ra + a) * (ATT_BN + 1) + cg] = p[a][0];
            Ps[(ra + a) * (ATT_BN + 1) + cg + 16] = p[a][1];
        }
        __syncthreads();
        const float *pa = Ps + ra * (ATT_BN + 1), *pb = pa + (ATT_BN + 1);
#pragma unroll 4
        for (int jj = 0; jj < ATT_BN; jj++) {
            float x = pa[jj], y = pb[jj];
            const float4 *vr = reinterpret_cast<const float4 *>(Vs + jj * ATT_HD + cg * 8);
            float4 v0 = vr[0], v1 = vr[1];
            float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int c = 0; c < 8; c++) {
                acc[0][c] = fmaf(x, vv[c], acc[0][c]);
                acc[1][c] = fmaf(y, vv[c], acc[1][c]);
            }
        }
    }
#pragma unroll
    for (int a = 0; a < 2; a++) {
        unsigned r = rA + a;
        if (r >= rows) continue;
        float inv = 1.0f / l[a];
        float4 *dst = reinterpret_cast<float4 *>(out + ((size_t)(g * rep + r / U.q_len) * T + U.q_off + r % U.q_len) *
                                                           ATT_HD +
                                                 cg * 8);
        dst[0] = make_float4(acc[a][0] * inv, acc[a][1] * inv, acc[a][2] * inv, acc[a][3] * inv);
        dst[1] = make_float4(acc[a][4] * inv, acc[a][5] * inv, acc[a][6] * inv, acc[a][7] * inv);
    }
}


// f32 -> two f16 planes: hi = f16(x), lo = f16(x - hi) (out = [hi: n | lo: n])
extern "C" __global__ void split_hilo_f32(const float *x, __half *out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    __half h = __float2half_rn(v);
    out[i] = h;
    out[n + i] = __float2half_rn(v - __half2float(h));
}

// Tree attention on tensor cores (FlashAttention-2 style, mma.sync m16n8k16, f32 accumulation), same units and
// result layout as attn_tree_f32. To keep f32 accuracy every operand is split into f16 hi + lo and each product is
// hi*hi + hi*lo + lo*hi (relative error ~2^-22). K and V come pre-split (split_hilo_f32 on the layer's K and V, and on
// the cached prefixes); with `v_exact` (f16 forward: V is an f16 value) the lo plane of V is zero and its products
// are skipped, which adds exactly nothing. Block: 4 warps, 64 query rows (16 per warp); keys in tiles of 32;
// fragments are read with ldmatrix (V transposed by ldmatrix.trans). Every row sees the same key tiles in the same
// order whatever else is packed, so results stay independent of batching.
// output of the tensor-core attention: f32 heads [NH, T, HD], or merged heads [T, NH * HD] in f16 / bf16
#define ATT_OUT_F32 0u
#define ATT_OUT_F16 1u
#define ATT_OUT_BF16 2u
#define TC_BM 128  // query rows per block: 8 warps x 16 (32 tokens x 4 heads of a K/V group)
#define TC_THREADS 256
#define TC_BN 32
#define TC_LD (ATT_HD + 8)

// not volatile: an MMA only reads and writes its registers, so the compiler may interleave independent MMAs (the
// order of the MMAs on one accumulator follows from its data dependence)
__device__ __forceinline__ void mma16816(float *c, const unsigned *a, const unsigned *b) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldsm4(unsigned *r, const __half *p) {
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ void ldsm4t(unsigned *r, const __half *p) {
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

// 16-byte asynchronous copy global -> shared; `bytes` 0 fills the 16 bytes with zeros (no read)
__device__ __forceinline__ void cp_async16(void *smem, const void *gmem, unsigned bytes) {
    unsigned a = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(gmem), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// 2^x by the special function unit (relative error about 2^-22, like expf; 2^-inf = 0)
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ unsigned pack2(__half a, __half b) {
    __half2 v = __halves2half2(a, b);  // a: low 16 bits (lower index)
    return *reinterpret_cast<unsigned *>(&v);
}

// QK3: S = Qh·Kh + Qh·Kl + Ql·Kh (f16 hi/lo split, ~f32 products) or only Qh·Kh. PL: P·V with P split into
// hi/lo (two MMAs) or P rounded to f16 (one MMA). Softmax, accumulation and output stay f32 in every variant.
// XOR the 16-byte chunks of each group of eight rows. ldmatrix receives the address of each
// row's contiguous eight-half segment, so only shared-memory placement changes. Global
// operands, key tiles, MMA order and softmax reductions stay identical to the padded layout.
template <bool SW128>
__device__ __forceinline__ unsigned tc_at(unsigned row, unsigned col) {
    return row * (SW128 ? ATT_HD : TC_LD) + (SW128 ? col ^ ((row & 7u) * 8u) : col);
}

template <bool QK3, bool PL, unsigned WARPS = 8, bool SW128 = false, bool F16 = false>
__device__ __forceinline__ void attn_tree_tc_body(const float *qkv, const __half *khl, const __half *vhl, void *out,
                                                  const TreeTable &tab, unsigned T, unsigned NH, unsigned NKV,
                                                  float scale, unsigned v_exact, unsigned out_mode) {
    constexpr unsigned BM = WARPS * 16, THREADS = WARPS * 32, LD = SW128 ? ATT_HD : TC_LD;
    // Shared memory holds one Q plane (hi, then lo) until each warp has its Q fragments in registers, then the K / V
    // tiles: 34 KiB per block.
    extern __shared__ __align__(16) unsigned char smraw[];
    __half *Qs = reinterpret_cast<__half *>(smraw);
    __half *Kh = reinterpret_cast<__half *>(smraw), *Kl = Kh + TC_BN * LD;
    __half *Vh = Kl + TC_BN * LD, *Vl = Vh + TC_BN * LD;  // V row-major [key][dim]
    const unsigned tid = threadIdx.x, w = tid / 32, lane = tid % 32, g = lane >> 2, t4 = lane & 3;
    const unsigned kvh = blockIdx.y, rep = NH / NKV;
    const TreeUnit &U = tab.u[tree_unit_of(tab, blockIdx.x)];
    const unsigned rows = rep * U.q_len, r0 = (blockIdx.x - U.tile0) * BM;
    unsigned lk = U.np;
    for (unsigned i = 0; i < U.nr; i++) lk += U.r_len[i];
    const size_t nkv_all = (size_t)NKV * T * ATT_HD, nkv_past = (size_t)NKV * U.np * ATT_HD;
    const __half *pkh = (const __half *)U.pkh, *pvh = (const __half *)U.pvh;
    const float *q = qkv;
    // A fragments of the warp's 16 query rows for the 8 steps of 16 dims: plane 0 = f16(x), plane 1 = f16(x - hi)
    unsigned qh[ATT_HD / 16][4], ql[ATT_HD / 16][4];
#pragma unroll
    for (int plane = 0; plane < (QK3 ? 2 : 1); plane++) {
        for (unsigned i = tid; i < BM * ATT_HD; i += THREADS) {
            unsigned rr = i / ATT_HD, d = i % ATT_HD, r = r0 + rr;
            float x =
                r < rows ? q[((size_t)(kvh * rep + r / U.q_len) * T + U.q_off + r % U.q_len) * ATT_HD + d] : 0.f;
            __half h = __float2half_rn(x);
            Qs[tc_at<SW128>(rr, d)] = plane == 0 ? h : __float2half_rn(x - __half2float(h));
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < ATT_HD / 16; ks++) {
            const unsigned qo = tc_at<SW128>(w * 16 + (lane % 16), ks * 16 + (lane / 16) * 8);
            ldsm4(plane == 0 ? qh[ks] : ql[ks], Qs + qo);
        }
        __syncthreads();  // the next plane / the K / V tiles reuse this memory
    }
    const unsigned rr2[2] = {w * 16 + g, w * 16 + g + 8};
    bool ok[2];
    unsigned lim[2];
    for (int a = 0; a < 2; a++) {
        unsigned r = r0 + rr2[a];
        ok[a] = r < rows;
        lim[a] = ok[a] ? tree_last_key(U, lk, r) : 0;
    }
    float o[ATT_HD / 8][4];
#pragma unroll
    for (int i = 0; i < ATT_HD / 8; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const unsigned planes = F16 ? 1 : (v_exact ? 1 : 2);
    const float scale2 = scale * 1.4426950408889634f;  // log2(e)
    for (unsigned j0 = 0; j0 < lk; j0 += TC_BN) {
        bool vis = (ok[0] && j0 <= lim[0]) || (ok[1] && j0 <= lim[1]);
        if (!__syncthreads_or(vis)) break;  // tiles are ordered: none after this one is visible either
        // 32 keys x 128 dims = 32 x 16 chunks of 8 halves (uint4) per plane
        for (unsigned i = tid; i < TC_BN * (ATT_HD / 8); i += THREADS) {
            unsigned jj = i / (ATT_HD / 8), c8 = (i % (ATT_HD / 8)) * 8, j = j0 + jj;
            uint4 kh = make_uint4(0, 0, 0, 0), kl = kh, vh = kh, vl = kh;
            const __half *ks = nullptr, *vs = nullptr;
            size_t plane_k = 0;
            if (j < U.np) {
                size_t off = ((size_t)kvh * U.np + j) * ATT_HD + c8;
                ks = pkh + off;
                vs = pvh + off;
                plane_k = nkv_past;
            } else if (j < lk) {
                unsigned jr = j - U.np, ri = 0;
                while (jr >= U.r_len[ri]) jr -= U.r_len[ri++];
                size_t off = ((size_t)kvh * T + U.r_off[ri] + jr) * ATT_HD + c8;
                ks = khl + off;
                vs = vhl + off;
                plane_k = nkv_all;
            }
            if (ks) {
                kh = *reinterpret_cast<const uint4 *>(ks);
                if (QK3) kl = *reinterpret_cast<const uint4 *>(ks + plane_k);
                vh = *reinterpret_cast<const uint4 *>(vs);
                if (planes == 2) vl = *reinterpret_cast<const uint4 *>(vs + plane_k);
            }
            *reinterpret_cast<uint4 *>(Kh + tc_at<SW128>(jj, c8)) = kh;
            if (QK3) *reinterpret_cast<uint4 *>(Kl + tc_at<SW128>(jj, c8)) = kl;
            *reinterpret_cast<uint4 *>(Vh + tc_at<SW128>(jj, c8)) = vh;
            if (planes == 2) *reinterpret_cast<uint4 *>(Vl + tc_at<SW128>(jj, c8)) = vl;
        }
        __syncthreads();
        // S = Q K^T: the warp's 16 rows x 32 keys (4 n8 tiles), dims in 8 steps of 16
        float s[TC_BN / 8][4];
#pragma unroll
        for (int nt = 0; nt < TC_BN / 8; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < ATT_HD / 16; ks++) {
            const unsigned *ah = qh[ks], *al = ql[ks];
#pragma unroll
            for (int np2 = 0; np2 < TC_BN / 16; np2++) {
                // two n8 key tiles (2*np2, 2*np2+1) x two dim halves
                const unsigned ko = tc_at<SW128>(np2 * 16 + (lane % 8) + (lane / 16) * 8, ks * 16 + ((lane / 8) % 2) * 8);
                unsigned bh[4], bl[4];
                ldsm4(bh, Kh + ko);
                if (QK3) ldsm4(bl, Kl + ko);
#pragma unroll
                for (int h2 = 0; h2 < 2; h2++) {
                    float *acc = s[2 * np2 + h2];
                    mma16816(acc, ah, bh + 2 * h2);
                    if (QK3) {
                        mma16816(acc, ah, bl + 2 * h2);
                        mma16816(acc, al, bh + 2 * h2);
                    }
                }
            }
        }
        // online softmax in base 2 (scores scaled by scale * log2(e)): element c of tile nt is row
        // (c >> 1 ? g + 8 : g), key nt*8 + 2*t4 + (c & 1)
        float p[TC_BN / 8][4];
#pragma unroll
        for (int a = 0; a < 2; a++) {
            float mt = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < TC_BN / 8; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    unsigned j = j0 + nt * 8 + 2 * t4 + e;
                    float x = (ok[a] && j <= lim[a]) ? s[nt][2 * a + e] * scale2 : -INFINITY;
                    p[nt][2 * a + e] = x;
                    mt = fmaxf(mt, x);
                }
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
            float mn = fmaxf(m[a], mt);
            float corr = m[a] == -INFINITY ? 0.f : ex2(m[a] - mn);
            float rs = 0.f;
#pragma unroll
            for (int nt = 0; nt < TC_BN / 8; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    float y = mn == -INFINITY ? 0.f : ex2(p[nt][2 * a + e] - mn);
                    p[nt][2 * a + e] = y;
                    rs += y;
                }
            rs += __shfl_xor_sync(0xffffffffu, rs, 1);
            rs += __shfl_xor_sync(0xffffffffu, rs, 2);
            l[a] = l[a] * corr + rs;
            m[a] = mn;
            if (corr != 1.f) {  // the running maximum changed (multiplying by 1 changes nothing)
#pragma unroll
                for (int dt = 0; dt < ATT_HD / 8; dt++) {
                    o[dt][2 * a] *= corr;
                    o[dt][2 * a + 1] *= corr;
                }
            }
        }
        // O += P V: P (16 x 32) as A in 2 k16 steps from the score fragments; V B-fragments via ldmatrix.trans
#pragma unroll
        for (int kk = 0; kk < TC_BN / 16; kk++) {
            __half h[8], lo[8];
            const float pv8[8] = {p[2 * kk][0], p[2 * kk][1], p[2 * kk][2], p[2 * kk][3],
                                  p[2 * kk + 1][0], p[2 * kk + 1][1], p[2 * kk + 1][2], p[2 * kk + 1][3]};
#pragma unroll
            for (int e = 0; e < 8; e++) {
                h[e] = __float2half_rn(pv8[e]);
                lo[e] = __float2half_rn(pv8[e] - __half2float(h[e]));
            }
            unsigned ph[4] = {pack2(h[0], h[1]), pack2(h[2], h[3]), pack2(h[4], h[5]), pack2(h[6], h[7])};
            unsigned pl[4] = {pack2(lo[0], lo[1]), pack2(lo[2], lo[3]), pack2(lo[4], lo[5]), pack2(lo[6], lo[7])};
#pragma unroll
            for (int dp = 0; dp < ATT_HD / 16; dp++) {
                // two n8 dim tiles (2*dp, 2*dp+1) x two key halves
                const unsigned vo = tc_at<SW128>(kk * 16 + (lane % 8) + ((lane / 8) % 2) * 8, dp * 16 + (lane / 16) * 8);
                unsigned bh[4];
                ldsm4t(bh, Vh + vo);
#pragma unroll
                for (int h2 = 0; h2 < 2; h2++) {
                    mma16816(o[2 * dp + h2], ph, bh + 2 * h2);
                    if (PL) mma16816(o[2 * dp + h2], pl, bh + 2 * h2);
                }
                if (planes == 2) {
                    unsigned bl[4];
                    ldsm4t(bl, Vl + vo);
#pragma unroll
                    for (int h2 = 0; h2 < 2; h2++) mma16816(o[2 * dp + h2], ph, bl + 2 * h2);
                }
            }
        }
    }
#pragma unroll
    for (int a = 0; a < 2; a++) {
        unsigned r = r0 + rr2[a];
        if (r >= rows) continue;
        float inv = 1.0f / l[a];
        const unsigned head = kvh * rep + r / U.q_len, tok = U.q_off + r % U.q_len;
        if (!F16 && out_mode == ATT_OUT_F32) {
            float *dst = (float *)out + ((size_t)head * T + tok) * ATT_HD;
#pragma unroll
            for (int dt = 0; dt < ATT_HD / 8; dt++)
                *reinterpret_cast<float2 *>(dst + dt * 8 + 2 * t4) =
                    make_float2(o[dt][2 * a] * inv, o[dt][2 * a + 1] * inv);
        } else {
            // merged heads [token, NH * HD] in the forward's dtype: what merge_heads makes of the f32 output
            const size_t at = ((size_t)tok * NH + head) * ATT_HD;
#pragma unroll
            for (int dt = 0; dt < ATT_HD / 8; dt++) {
                const float x0 = o[dt][2 * a] * inv, x1 = o[dt][2 * a + 1] * inv;
                if (F16 || out_mode == ATT_OUT_F16) {
                    __half *dst = (__half *)out + at + dt * 8 + 2 * t4;
                    dst[0] = from_f<__half>(x0);
                    dst[1] = from_f<__half>(x1);
                } else {
                    __nv_bfloat16 *dst = (__nv_bfloat16 *)out + at + dt * 8 + 2 * t4;
                    dst[0] = from_f<__nv_bfloat16>(x0);
                    dst[1] = from_f<__nv_bfloat16>(x1);
                }
            }
        }
    }
}


#ifdef BASAL_WGMMA
// Hopper (sm_90a) tree attention with warpgroup MMAs (wgmma): the arithmetic of attn_tree_tc (QK3, PL), the products
// issued in its order, so that every accumulator sees the same sequence of k16 steps (on H100 the outputs are bitwise
// those of attn_tree_tc). Operands in shared memory use the layout without swizzle, core matrices of 8 rows x 8 halves
// (128 bytes): Q hi / lo for the whole block and the K tile K-major (A and B of S = Q K^T), the V tile MN-major as it
// comes from memory (B of O = P V); P hi / lo are A operands from registers in the fragments of mma.sync. Without the
// Q fragments in registers a thread needs 127 registers, so two blocks run on an SM.
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
// shared memory written by threads (generic proxy) is read by wgmma (async proxy)
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
// keeps the compiler from moving reads / writes of accumulators across the asynchronous MMAs
__device__ __forceinline__ void wg_reg(float &x) { asm volatile("" : "+f"(x)::"memory"); }

// No-swizzle descriptor: lbo between core matrices along K, sbo along M / N. SW128 uses the canonical K/MN-major
// strides below and mode 1 in bits 63:62. All plane bases are 1024-byte aligned, so the swizzle base offset is zero.
template <bool SW128 = false>
__device__ __forceinline__ unsigned long long wg_desc(const void *smem, unsigned lbo, unsigned sbo) {
    unsigned long long a = (unsigned long long)__cvta_generic_to_shared(smem);
    return ((a & 0x3FFFF) >> 4) | ((unsigned long long)(lbo >> 4) << 16) | ((unsigned long long)(sbo >> 4) << 32)
           | (SW128 ? 1ull << 62 : 0ull);
}

// S += A B, m64n32k16, A and B from shared memory, both K-major
__device__ __forceinline__ void wgmma_m64n32_ss(float *d, unsigned long long a, unsigned long long b) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "l"(a), "l"(b));
}

// D += A B, m64n128k16, A from registers, B from shared memory in the MN-major layout (imm-trans-b = 1)
__device__ __forceinline__ void wgmma_m64n128_tb(float *d, const unsigned *a, unsigned long long b) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}

#define WG_CORE 64  // halves per core matrix (8 x 8)
// K-major [rows][128 dims] (the K tile as B of S = Q K^T, Q as A): core (row / 8, dim / 8) at (row / 8) * 16 + dim / 8
template <bool SW128 = false>
__device__ __forceinline__ unsigned wg_k_at(unsigned j, unsigned d) {
    if (SW128) {
        // 8 rows x 64 halves per swizzle atom; two atoms along the 128-wide K dimension.
        // Swizzle<3,4,3> in byte addresses, expressed here in half indices.
        unsigned x = (j / 8) * 1024 + (d / 64) * 512 + (j % 8) * 64 + d % 64;
        return x ^ ((x >> 3) & 56);
    }
    return ((j / 8) * 16 + d / 8) * WG_CORE + (j % 8) * 8 + d % 8;
}
// the V tile [32 keys][128 dims] as B of O = P V (N = dims, K = keys), MN-major: core (dim / 8, key / 8) at
// (dim / 8) * 4 + key / 8, a core row is one key (8 dims, as in memory)
template <bool SW128 = false>
__device__ __forceinline__ unsigned wg_v_at(unsigned j, unsigned d) {
    if (SW128) {
        // MN-major atom: 64 output dims x 8 keys. LBO advances 64 dims, SBO advances 8 keys.
        unsigned x = (d / 64) * (TC_BN * 64) + j * 64 + d % 64;
        return x ^ ((x >> 3) & 56);
    }
    return ((d / 8) * 4 + j / 8) * WG_CORE + (j % 8) * 8 + d % 8;
}

// PIPE (f16 forward only, V lo not read): two K / V stages filled by cp.async, the next tile loading while the
// current one is computed
// WGS warpgroups per block, 64 query rows each (BM = 64 * WGS): one warpgroup gives twice the blocks of
// two, for short prompts; a row computes the same either way (the same key tiles in the same order).
template <bool PIPE, unsigned WGS = 2, bool COALESCED = false, bool SW128 = false>
__device__ __forceinline__ void attn_tree_wg_body(const float *qkv, const __half *khl, const __half *vhl, void *out,
                                                  const TreeTable &tab, unsigned T, unsigned NH, unsigned NKV,
                                                  float scale, unsigned v_exact, unsigned out_mode) {
    // Shared memory: Q hi and lo [128 rows][128 dims] (wg_k_at), then the K hi / lo (wg_k_at) and V hi / lo (wg_v_at)
    // tiles: 96 KiB per block; PIPE: two stages of K hi / lo and V hi, 112 KiB.
    constexpr unsigned BM = 64 * WGS, THREADS = 128 * WGS;
    extern __shared__ __align__(1024) unsigned char smraw[];
    __half *Qs = reinterpret_cast<__half *>(smraw), *Kst = Qs + 2 * BM * ATT_HD;
    __half *Kh = Kst, *Kl = Kh + TC_BN * ATT_HD;
    __half *Vh = Kl + TC_BN * ATT_HD, *Vl = Vh + TC_BN * ATT_HD;
    const unsigned tid = threadIdx.x, w = tid / 32, lane = tid % 32, g = lane >> 2, t4 = lane & 3;
    const unsigned kvh = blockIdx.y, rep = NH / NKV;
    const TreeUnit &U = tab.u[tree_unit_of(tab, blockIdx.x)];
    const unsigned rows = rep * U.q_len, r0 = (blockIdx.x - U.tile0) * BM;
    unsigned lk = U.np;
    for (unsigned i = 0; i < U.nr; i++) lk += U.r_len[i];
    const size_t nkv_all = (size_t)NKV * T * ATT_HD, nkv_past = (size_t)NKV * U.np * ATT_HD;
    const __half *pkh = (const __half *)U.pkh, *pvh = (const __half *)U.pvh;
    const float *q = qkv;
    // Q split into f16 hi = f16(x) and lo = f16(x - hi), in place for the whole block (the first tile's fence and
    // barrier make it visible to wgmma)
    for (unsigned i = tid; i < BM * ATT_HD; i += THREADS) {
        unsigned rr = i / ATT_HD, d = i % ATT_HD, r = r0 + rr;
        float x = r < rows ? q[((size_t)(kvh * rep + r / U.q_len) * T + U.q_off + r % U.q_len) * ATT_HD + d] : 0.f;
        __half h = __float2half_rn(x);
        Qs[wg_k_at<SW128>(rr, d)] = h;
        Qs[BM * ATT_HD + wg_k_at<SW128>(rr, d)] = __float2half_rn(x - __half2float(h));
    }
    const unsigned rr2[2] = {w * 16 + g, w * 16 + g + 8};
    bool ok[2];
    unsigned lim[2];
    for (int a = 0; a < 2; a++) {
        unsigned r = r0 + rr2[a];
        ok[a] = r < rows;
        lim[a] = ok[a] ? tree_last_key(U, lk, r) : 0;
    }
    float o[ATT_HD / 8][4];
#pragma unroll
    for (int i = 0; i < ATT_HD / 8; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const unsigned planes = v_exact ? 1 : 2;
    const float scale2 = scale * 1.4426950408889634f;  // log2(e)
    // PIPE: the source of the chunk c8 of key j (false past the last key: zeros)
    auto key_src = [&](unsigned j, unsigned c8, const __half *&ks, const __half *&vs, size_t &plane) {
        if (j < U.np) {
            size_t off = ((size_t)kvh * U.np + j) * ATT_HD + c8;
            ks = pkh + off;
            vs = pvh + off;
            plane = nkv_past;
            return true;
        }
        if (j < lk) {
            unsigned jr = j - U.np, ri = 0;
            while (jr >= U.r_len[ri]) jr -= U.r_len[ri++];
            size_t off = ((size_t)kvh * T + U.r_off[ri] + jr) * ATT_HD + c8;
            ks = khl + off;
            vs = vhl + off;
            plane = nkv_all;
            return true;
        }
        ks = khl;
        vs = vhl;
        plane = 0;
        return false;
    };
    // PIPE: asynchronous copies of the tile at key j0 into stage st (K hi, K lo, V hi)
    auto load_stage = [&](unsigned j0, unsigned st) {
        __half *kh = Kst + st * 3 * TC_BN * ATT_HD, *kl = kh + TC_BN * ATT_HD, *vh = kl + TC_BN * ATT_HD;
        for (unsigned i = tid; i < TC_BN * (ATT_HD / 8); i += THREADS) {
            // Both assignments cover every (key, chunk) once and write the same shared-memory locations.
            // Row-major loads let a warp read two complete keys instead of eight partial keys; the WGMMA
            // descriptors and arithmetic are unchanged. Keep the original mapping for controlled A/B.
            unsigned jj = COALESCED ? i / (ATT_HD / 8) : (i / 128) * 8 + i % 8;
            unsigned c8 = COALESCED ? (i % (ATT_HD / 8)) * 8 : ((i / 8) % 16) * 8;
            const __half *ks, *vs;
            size_t plane;
            const unsigned n = key_src(j0 + jj, c8, ks, vs, plane) ? 16 : 0;
            cp_async16(kh + wg_k_at<SW128>(jj, c8), ks, n);
            cp_async16(kl + wg_k_at<SW128>(jj, c8), ks + plane, n);
            cp_async16(vh + wg_v_at<SW128>(jj, c8), vs, n);
        }
    };
    if (PIPE) {
        load_stage(0, 0);
        cp_async_commit();
    }
    unsigned tile = 0;
    for (unsigned j0 = 0; j0 < lk; j0 += TC_BN, tile++) {
        bool vis = (ok[0] && j0 <= lim[0]) || (ok[1] && j0 <= lim[1]);
        if (!__syncthreads_or(vis)) break;  // tiles are ordered: none after this one is visible either
        if (PIPE) {
            // the stage of the next tile was read by the previous one, which every thread has finished (barrier above)
            if (j0 + TC_BN < lk) load_stage(j0 + TC_BN, (tile + 1) & 1);
            cp_async_commit();
            cp_async_wait<1>();  // this tile's copies (the one group issued before)
            Kh = Kst + (tile & 1) * 3 * TC_BN * ATT_HD;
            Kl = Kh + TC_BN * ATT_HD;
            Vh = Kl + TC_BN * ATT_HD;
        } else {
            // 32 keys x 128 dims = 32 x 16 chunks of 8 halves (uint4) per plane; 8 neighbouring threads take 8 keys
            // of one chunk, so that their K stores fill one core matrix
            for (unsigned i = tid; i < TC_BN * (ATT_HD / 8); i += THREADS) {
                unsigned jj = (i / 128) * 8 + i % 8, c8 = ((i / 8) % 16) * 8, j = j0 + jj;
                uint4 kh = make_uint4(0, 0, 0, 0), kl = kh, vh = kh, vl = kh;
                const __half *ks = nullptr, *vs = nullptr;
                size_t plane_k = 0;
                if (j < U.np) {
                    size_t off = ((size_t)kvh * U.np + j) * ATT_HD + c8;
                    ks = pkh + off;
                    vs = pvh + off;
                    plane_k = nkv_past;
                } else if (j < lk) {
                    unsigned jr = j - U.np, ri = 0;
                    while (jr >= U.r_len[ri]) jr -= U.r_len[ri++];
                    size_t off = ((size_t)kvh * T + U.r_off[ri] + jr) * ATT_HD + c8;
                    ks = khl + off;
                    vs = vhl + off;
                    plane_k = nkv_all;
                }
                if (ks) {
                    kh = *reinterpret_cast<const uint4 *>(ks);
                    kl = *reinterpret_cast<const uint4 *>(ks + plane_k);
                    vh = *reinterpret_cast<const uint4 *>(vs);
                    if (planes == 2) vl = *reinterpret_cast<const uint4 *>(vs + plane_k);
                }
                *reinterpret_cast<uint4 *>(Kh + wg_k_at<SW128>(jj, c8)) = kh;
                *reinterpret_cast<uint4 *>(Kl + wg_k_at<SW128>(jj, c8)) = kl;
                *reinterpret_cast<uint4 *>(Vh + wg_v_at<SW128>(jj, c8)) = vh;
                if (planes == 2) *reinterpret_cast<uint4 *>(Vl + wg_v_at<SW128>(jj, c8)) = vl;
            }
        }
        fence_async_smem();
        __syncthreads();
        // S = Q K^T: the warpgroup's 64 rows x 32 keys, dims in 8 steps of 16 (hh, hl, lh per step as attn_tree_tc)
        float s[TC_BN / 8][4];
#pragma unroll
        for (int nt = 0; nt < TC_BN / 8; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
        float *sf = &s[0][0];
#pragma unroll
        for (int e = 0; e < TC_BN / 2; e++) wg_reg(sf[e]);
        wg_fence();
#pragma unroll
        for (int ks = 0; ks < ATT_HD / 16; ks++) {
            // K-major: SBO advances 8 rows (2048 bytes in both layouts); swizzled LBO is unused (encoded as 1).
            const unsigned koff = wg_k_at<SW128>(0, ks * 16);
            const unsigned klbo = SW128 ? 16 : 2 * WG_CORE;
            const unsigned long long bh = wg_desc<SW128>(Kh + koff, klbo, 32 * WG_CORE);
            const unsigned long long bl = wg_desc<SW128>(Kl + koff, klbo, 32 * WG_CORE);
            // A: the warpgroup's 64 rows (8 groups of 8 rows, 16 core matrices each)
            const __half *qw = Qs + wg_k_at<SW128>((w / 4) * 64, ks * 16);
            const unsigned long long ah = wg_desc<SW128>(qw, klbo, 32 * WG_CORE);
            const unsigned long long al = wg_desc<SW128>(qw + BM * ATT_HD, klbo, 32 * WG_CORE);
            wgmma_m64n32_ss(sf, ah, bh);
            wgmma_m64n32_ss(sf, ah, bl);
            wgmma_m64n32_ss(sf, al, bh);
        }
        wg_commit();
        wg_wait0();
#pragma unroll
        for (int e = 0; e < TC_BN / 2; e++) wg_reg(sf[e]);
        // online softmax in base 2 (scores scaled by scale * log2(e)): element c of tile nt is row
        // (c >> 1 ? g + 8 : g), key nt*8 + 2*t4 + (c & 1)
        float p[TC_BN / 8][4];
#pragma unroll
        for (int a = 0; a < 2; a++) {
            float mt = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < TC_BN / 8; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    unsigned j = j0 + nt * 8 + 2 * t4 + e;
                    float x = (ok[a] && j <= lim[a]) ? s[nt][2 * a + e] * scale2 : -INFINITY;
                    p[nt][2 * a + e] = x;
                    mt = fmaxf(mt, x);
                }
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
            float mn = fmaxf(m[a], mt);
            float corr = m[a] == -INFINITY ? 0.f : ex2(m[a] - mn);
            float rs = 0.f;
#pragma unroll
            for (int nt = 0; nt < TC_BN / 8; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    float y = mn == -INFINITY ? 0.f : ex2(p[nt][2 * a + e] - mn);
                    p[nt][2 * a + e] = y;
                    rs += y;
                }
            rs += __shfl_xor_sync(0xffffffffu, rs, 1);
            rs += __shfl_xor_sync(0xffffffffu, rs, 2);
            l[a] = l[a] * corr + rs;
            m[a] = mn;
            if (corr != 1.f) {  // the running maximum changed (multiplying by 1 changes nothing)
#pragma unroll
                for (int dt = 0; dt < ATT_HD / 8; dt++) {
                    o[dt][2 * a] *= corr;
                    o[dt][2 * a + 1] *= corr;
                }
            }
        }
        // O += P V: P (64 x 32) as A in 2 k16 steps from the score fragments (ph, pl, then the V lo plane per step as
        // attn_tree_tc)
        float *of = &o[0][0];
        unsigned pha[TC_BN / 16][4], pla[TC_BN / 16][4];
#pragma unroll
        for (int kk = 0; kk < TC_BN / 16; kk++) {
            __half h[8], lo[8];
            const float pv8[8] = {p[2 * kk][0], p[2 * kk][1], p[2 * kk][2], p[2 * kk][3],
                                  p[2 * kk + 1][0], p[2 * kk + 1][1], p[2 * kk + 1][2], p[2 * kk + 1][3]};
#pragma unroll
            for (int e = 0; e < 8; e++) {
                h[e] = __float2half_rn(pv8[e]);
                lo[e] = __float2half_rn(pv8[e] - __half2float(h[e]));
            }
            pha[kk][0] = pack2(h[0], h[1]);
            pha[kk][1] = pack2(h[2], h[3]);
            pha[kk][2] = pack2(h[4], h[5]);
            pha[kk][3] = pack2(h[6], h[7]);
            pla[kk][0] = pack2(lo[0], lo[1]);
            pla[kk][1] = pack2(lo[2], lo[3]);
            pla[kk][2] = pack2(lo[4], lo[5]);
            pla[kk][3] = pack2(lo[6], lo[7]);
        }
#pragma unroll
        for (int e = 0; e < ATT_HD / 2; e++) wg_reg(of[e]);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < TC_BN / 16; kk++) {
            // MN-major SW128: LBO advances 64 dims (4096 bytes), SBO advances 8 keys (1024 bytes).
            const unsigned voff = wg_v_at<SW128>(kk * 16, 0);
            const unsigned vlbo = SW128 ? TC_BN * 128 : 2 * WG_CORE, vsbo = SW128 ? 1024 : 8 * WG_CORE;
            const unsigned long long bh = wg_desc<SW128>(Vh + voff, vlbo, vsbo);
            const unsigned long long bl = wg_desc<SW128>(Vl + voff, vlbo, vsbo);
            wgmma_m64n128_tb(of, pha[kk], bh);
            wgmma_m64n128_tb(of, pla[kk], bh);
            if (planes == 2) wgmma_m64n128_tb(of, pha[kk], bl);
        }
        wg_commit();
        wg_wait0();
#pragma unroll
        for (int e = 0; e < ATT_HD / 2; e++) wg_reg(of[e]);
    }
    if (PIPE) cp_async_wait<0>();  // a prefetched tile after the last visible one
#pragma unroll
    for (int a = 0; a < 2; a++) {
        unsigned r = r0 + rr2[a];
        if (r >= rows) continue;
        float inv = 1.0f / l[a];
        const unsigned head = kvh * rep + r / U.q_len, tok = U.q_off + r % U.q_len;
        if (out_mode == ATT_OUT_F32) {
            float *dst = (float *)out + ((size_t)head * T + tok) * ATT_HD;
#pragma unroll
            for (int dt = 0; dt < ATT_HD / 8; dt++)
                *reinterpret_cast<float2 *>(dst + dt * 8 + 2 * t4) =
                    make_float2(o[dt][2 * a] * inv, o[dt][2 * a + 1] * inv);
        } else {
            // merged heads [token, NH * HD] in the forward's dtype: what merge_heads makes of the f32 output
            const size_t at = ((size_t)tok * NH + head) * ATT_HD;
#pragma unroll
            for (int dt = 0; dt < ATT_HD / 8; dt++) {
                const float x0 = o[dt][2 * a] * inv, x1 = o[dt][2 * a + 1] * inv;
                if (out_mode == ATT_OUT_F16) {
                    __half *dst = (__half *)out + at + dt * 8 + 2 * t4;
                    dst[0] = from_f<__half>(x0);
                    dst[1] = from_f<__half>(x1);
                } else {
                    __nv_bfloat16 *dst = (__nv_bfloat16 *)out + at + dt * 8 + 2 * t4;
                    dst[0] = from_f<__nv_bfloat16>(x0);
                    dst[1] = from_f<__nv_bfloat16>(x1);
                }
            }
        }
    }
}


extern "C" __global__ void __launch_bounds__(TC_THREADS, 2)
    attn_tree_wg(const float *qkv, const __half *khl, const __half *vhl, void *out, TreeTable tab, unsigned T, unsigned NH,
                 unsigned NKV, float scale, unsigned v_exact, unsigned out_mode) {
    attn_tree_wg_body<false>(qkv, khl, vhl, out, tab, T, NH, NKV, scale, v_exact, out_mode);
}
extern "C" __global__ void __launch_bounds__(TC_THREADS, 2)
    attn_tree_wgp(const float *qkv, const __half *khl, const __half *vhl, void *out, TreeTable tab, unsigned T,
                  unsigned NH, unsigned NKV, float scale, unsigned v_exact, unsigned out_mode) {
    attn_tree_wg_body<true>(qkv, khl, vhl, out, tab, T, NH, NKV, scale, v_exact, out_mode);
}
extern "C" __global__ void __launch_bounds__(128, 2)
    attn_tree_wgp64(const float *qkv, const __half *khl, const __half *vhl, void *out, TreeTable tab, unsigned T,
                    unsigned NH, unsigned NKV, float scale, unsigned v_exact, unsigned out_mode) {
    attn_tree_wg_body<true, 1>(qkv, khl, vhl, out, tab, T, NH, NKV, scale, v_exact, out_mode);
}
extern "C" __global__ void __launch_bounds__(TC_THREADS, 2)
    attn_tree_wgp_coalesced(const float *qkv, const __half *khl, const __half *vhl, void *out, TreeTable tab, unsigned T,
                            unsigned NH, unsigned NKV, float scale, unsigned v_exact, unsigned out_mode) {
    attn_tree_wg_body<true, 2, true>(qkv, khl, vhl, out, tab, T, NH, NKV, scale, v_exact, out_mode);
}
extern "C" __global__ void __launch_bounds__(128, 2)
    attn_tree_wgp64_coalesced(const float *qkv, const __half *khl, const __half *vhl, void *out, TreeTable tab, unsigned T,
                              unsigned NH, unsigned NKV, float scale, unsigned v_exact, unsigned out_mode) {
    attn_tree_wg_body<true, 1, true>(qkv, khl, vhl, out, tab, T, NH, NKV, scale, v_exact, out_mode);
}
extern "C" __global__ void __launch_bounds__(TC_THREADS, 2)
    attn_tree_wgp_sw128(const float *qkv, const __half *khl, const __half *vhl, void *out, TreeTable tab, unsigned T,
                        unsigned NH, unsigned NKV, float scale, unsigned v_exact, unsigned out_mode) {
    attn_tree_wg_body<true, 2, true, true>(qkv, khl, vhl, out, tab, T, NH, NKV, scale, v_exact, out_mode);
}
extern "C" __global__ void __launch_bounds__(128, 2)
    attn_tree_wgp64_sw128(const float *qkv, const __half *khl, const __half *vhl, void *out, TreeTable tab, unsigned T,
                          unsigned NH, unsigned NKV, float scale, unsigned v_exact, unsigned out_mode) {
    attn_tree_wg_body<true, 1, true, true>(qkv, khl, vhl, out, tab, T, NH, NKV, scale, v_exact, out_mode);
}
#endif  // BASAL_WGMMA

template <bool QK3, bool PL>
__device__ __forceinline__ void attn_tree_tc_pipe_body(const float *qkv, const __half *khl, const __half *vhl, float *out,
                                                  const TreeTable &tab, unsigned T, unsigned NH, unsigned NKV,
                                                  float scale, unsigned v_exact) {
    // Shared memory holds one Q plane (hi, then lo) until each warp has its Q fragments in registers, then the K / V
    // tile stages.
    extern __shared__ __align__(16) unsigned char smraw[];
    __half *Qs = reinterpret_cast<__half *>(smraw);
    // two stages of K tiles [Kh, Kl] and two of V tiles [Vh, Vl] (V row-major [key][dim]): 68 KiB per block
    __half *Kst = reinterpret_cast<__half *>(smraw), *Vst = Kst + 4 * TC_BN * TC_LD;
    const unsigned tid = threadIdx.x, w = tid / 32, lane = tid % 32, g = lane >> 2, t4 = lane & 3;
    const unsigned kvh = blockIdx.y, rep = NH / NKV;
    const TreeUnit &U = tab.u[tree_unit_of(tab, blockIdx.x)];
    const unsigned rows = rep * U.q_len, r0 = (blockIdx.x - U.tile0) * TC_BM;
    unsigned lk = U.np;
    for (unsigned i = 0; i < U.nr; i++) lk += U.r_len[i];
    const size_t nkv_all = (size_t)NKV * T * ATT_HD, nkv_past = (size_t)NKV * U.np * ATT_HD;
    const __half *pkh = (const __half *)U.pkh, *pvh = (const __half *)U.pvh;
    const float *q = qkv;
    // A fragments of the warp's 16 query rows for the 8 steps of 16 dims: plane 0 = f16(x), plane 1 = f16(x - hi)
    unsigned qh[ATT_HD / 16][4], ql[ATT_HD / 16][4];
#pragma unroll
    for (int plane = 0; plane < (QK3 ? 2 : 1); plane++) {
        for (unsigned i = tid; i < TC_BM * ATT_HD; i += TC_THREADS) {
            unsigned rr = i / ATT_HD, d = i % ATT_HD, r = r0 + rr;
            float x =
                r < rows ? q[((size_t)(kvh * rep + r / U.q_len) * T + U.q_off + r % U.q_len) * ATT_HD + d] : 0.f;
            __half h = __float2half_rn(x);
            Qs[rr * TC_LD + d] = plane == 0 ? h : __float2half_rn(x - __half2float(h));
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < ATT_HD / 16; ks++) {
            const unsigned qo = (w * 16 + (lane % 16)) * TC_LD + ks * 16 + (lane / 16) * 8;
            ldsm4(plane == 0 ? qh[ks] : ql[ks], Qs + qo);
        }
        __syncthreads();  // the next plane / the K / V tiles reuse this memory
    }
    const unsigned rr2[2] = {w * 16 + g, w * 16 + g + 8};
    bool ok[2];
    unsigned lim[2];
    for (int a = 0; a < 2; a++) {
        unsigned r = r0 + rr2[a];
        ok[a] = r < rows;
        lim[a] = ok[a] ? tree_last_key(U, lk, r) : 0;
    }
    float o[ATT_HD / 8][4];
#pragma unroll
    for (int i = 0; i < ATT_HD / 8; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const unsigned planes = v_exact ? 1 : 2;
    const float scale2 = scale * 1.4426950408889634f;  // log2(e)
    // tiles to visit: those with a key visible to some row of the block (as the early exit of attn_tree_tc)
    unsigned maxlim = 0;
    for (unsigned rr = 0; rr < TC_BM; rr++)
        if (r0 + rr < rows) maxlim = max(maxlim, tree_last_key(U, lk, r0 + rr));
    const unsigned ntiles = maxlim / TC_BN + 1;
    // address of the chunk c8 of key j (and the offset of its lo plane); false past the last key
    auto key_src = [&](unsigned j, unsigned c8, const __half *&ks, const __half *&vs, size_t &plane) {
        if (j < U.np) {
            size_t off = ((size_t)kvh * U.np + j) * ATT_HD + c8;
            ks = pkh + off;
            vs = pvh + off;
            plane = nkv_past;
            return true;
        }
        if (j < lk) {
            unsigned jr = j - U.np, ri = 0;
            while (jr >= U.r_len[ri]) jr -= U.r_len[ri++];
            size_t off = ((size_t)kvh * T + U.r_off[ri] + jr) * ATT_HD + c8;
            ks = khl + off;
            vs = vhl + off;
            plane = nkv_all;
            return true;
        }
        ks = khl;
        vs = vhl;
        plane = 0;
        return false;
    };
    // the tile at key j0 as one contiguous run of keys (in the prefix or in one range): its first key and lo plane
    // offset; false when it crosses a boundary or the end (then every key is looked up)
    auto tile_src = [&](unsigned j0, const __half *&kb, const __half *&vb, size_t &plane) {
        if (j0 + TC_BN <= U.np) {
            size_t off = ((size_t)kvh * U.np + j0) * ATT_HD;
            kb = pkh + off;
            vb = pvh + off;
            plane = nkv_past;
            return true;
        }
        if (j0 >= U.np) {
            unsigned jr = j0 - U.np, ri = 0;
            while (ri + 1 < U.nr && jr >= U.r_len[ri]) jr -= U.r_len[ri++];
            if (jr + TC_BN <= U.r_len[ri]) {
                size_t off = ((size_t)kvh * T + U.r_off[ri] + jr) * ATT_HD;
                kb = khl + off;
                vb = vhl + off;
                plane = nkv_all;
                return true;
            }
        }
        return false;
    };
    // asynchronous copies of the tile at key j0 into a K or a V stage (32 keys x 16 chunks of 8 halves per plane)
    auto load_k = [&](unsigned j0, unsigned st) {
        __half *Kh = Kst + st * 2 * TC_BN * TC_LD, *Kl = Kh + TC_BN * TC_LD;
        const __half *kb, *vb;
        size_t tp;
        const bool run = tile_src(j0, kb, vb, tp);
        for (unsigned i = tid; i < TC_BN * (ATT_HD / 8); i += TC_THREADS) {
            unsigned jj = i / (ATT_HD / 8), c8 = (i % (ATT_HD / 8)) * 8;
            const __half *ks = kb + jj * ATT_HD + c8, *vs;
            size_t plane = tp;
            unsigned n = 16;
            if (!run) n = key_src(j0 + jj, c8, ks, vs, plane) ? 16 : 0;
            cp_async16(Kh + jj * TC_LD + c8, ks, n);
            if (QK3) cp_async16(Kl + jj * TC_LD + c8, ks + plane, n);
        }
    };
    auto load_v = [&](unsigned j0, unsigned st) {
        __half *Vh = Vst + st * 2 * TC_BN * TC_LD, *Vl = Vh + TC_BN * TC_LD;
        const __half *kb, *vb;
        size_t tp;
        const bool run = tile_src(j0, kb, vb, tp);
        for (unsigned i = tid; i < TC_BN * (ATT_HD / 8); i += TC_THREADS) {
            unsigned jj = i / (ATT_HD / 8), c8 = (i % (ATT_HD / 8)) * 8;
            const __half *ks, *vs = vb + jj * ATT_HD + c8;
            size_t plane = tp;
            unsigned n = 16;
            if (!run) n = key_src(j0 + jj, c8, ks, vs, plane) ? 16 : 0;
            cp_async16(Vh + jj * TC_LD + c8, vs, n);
            if (planes == 2) cp_async16(Vl + jj * TC_LD + c8, vs + plane, n);
        }
    };
    // Pipeline: iteration t uses V_t and K_{t+1} while V_{t+1} and K_{t+2} are copied; the scores of tile t + 1
    // (tensor cores) are computed next to the softmax and P V of tile t, so the two overlap. Each row does the same
    // operations in the same order as attn_tree_tc.
    float sc[TC_BN / 8][4];
    load_k(0, 0);
    load_v(0, 0);
    cp_async_commit();
    if (ntiles > 1) load_k(TC_BN, 1);
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();
    {
        const __half *Kh = Kst, *Kl = Kst + TC_BN * TC_LD;
        // S = Q K^T: the warp's 16 rows x 32 keys (4 n8 tiles), dims in 8 steps of 16
        float sn[TC_BN / 8][4];
#pragma unroll
        for (int nt = 0; nt < TC_BN / 8; nt++) sn[nt][0] = sn[nt][1] = sn[nt][2] = sn[nt][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < ATT_HD / 16; ks++) {
            const unsigned *ah = qh[ks], *al = ql[ks];
#pragma unroll
            for (int np2 = 0; np2 < TC_BN / 16; np2++) {
                // two n8 key tiles (2*np2, 2*np2+1) x two dim halves
                const unsigned ko = (np2 * 16 + (lane % 8) + (lane / 16) * 8) * TC_LD + ks * 16 + ((lane / 8) % 2) * 8;
                unsigned bh[4], bl[4];
                ldsm4(bh, Kh + ko);
                if (QK3) ldsm4(bl, Kl + ko);
#pragma unroll
                for (int h2 = 0; h2 < 2; h2++) {
                    float *acc = sn[2 * np2 + h2];
                    mma16816(acc, ah, bh + 2 * h2);
                    if (QK3) {
                        mma16816(acc, ah, bl + 2 * h2);
                        mma16816(acc, al, bh + 2 * h2);
                    }
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < TC_BN / 8; nt++)
#pragma unroll
            for (int c = 0; c < 4; c++) sc[nt][c] = sn[nt][c];
    }
    for (unsigned t = 0; t < ntiles; t++) {
        const unsigned j0 = t * TC_BN, st = t & 1;
        __syncthreads();  // every warp is done with K stage st (tile t) and V stage st ^ 1 (tile t - 1)
        if (t + 1 < ntiles) load_v(j0 + TC_BN, st ^ 1);
        if (t + 2 < ntiles) load_k(j0 + 2 * TC_BN, st);
        cp_async_commit();
        cp_async_wait<1>();  // K_{t+1} and V_t have arrived
        __syncthreads();
        float sn[TC_BN / 8][4];
        {
            // also in the last iteration (on a stale stage, result unused): one basic block with the softmax, so
            // the compiler can interleave the two
            const __half *Kh = Kst + (st ^ 1) * 2 * TC_BN * TC_LD, *Kl = Kh + TC_BN * TC_LD;
        // S = Q K^T: the warp's 16 rows x 32 keys (4 n8 tiles), dims in 8 steps of 16
#pragma unroll
        for (int nt = 0; nt < TC_BN / 8; nt++) sn[nt][0] = sn[nt][1] = sn[nt][2] = sn[nt][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < ATT_HD / 16; ks++) {
            const unsigned *ah = qh[ks], *al = ql[ks];
#pragma unroll
            for (int np2 = 0; np2 < TC_BN / 16; np2++) {
                // two n8 key tiles (2*np2, 2*np2+1) x two dim halves
                const unsigned ko = (np2 * 16 + (lane % 8) + (lane / 16) * 8) * TC_LD + ks * 16 + ((lane / 8) % 2) * 8;
                unsigned bh[4], bl[4];
                ldsm4(bh, Kh + ko);
                if (QK3) ldsm4(bl, Kl + ko);
#pragma unroll
                for (int h2 = 0; h2 < 2; h2++) {
                    float *acc = sn[2 * np2 + h2];
                    mma16816(acc, ah, bh + 2 * h2);
                    if (QK3) {
                        mma16816(acc, ah, bl + 2 * h2);
                        mma16816(acc, al, bh + 2 * h2);
                    }
                }
            }
        }
        }
        const __half *Vh = Vst + st * 2 * TC_BN * TC_LD, *Vl = Vh + TC_BN * TC_LD;
        // online softmax in base 2 (scores scaled by scale * log2(e)): element c of tile nt is row
        // (c >> 1 ? g + 8 : g), key nt*8 + 2*t4 + (c & 1)
        float p[TC_BN / 8][4];
        // every key of the tile visible to every row of the warp: no mask (same values as with it)
        const bool full = __all_sync(0xffffffffu, ok[0] && ok[1] && j0 + TC_BN - 1 <= min(lim[0], lim[1]));
#pragma unroll
        for (int a = 0; a < 2; a++) {
            float mt = -INFINITY;
            if (full) {
#pragma unroll
                for (int nt = 0; nt < TC_BN / 8; nt++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        float x = sc[nt][2 * a + e] * scale2;
                        p[nt][2 * a + e] = x;
                        mt = fmaxf(mt, x);
                    }
            } else {
#pragma unroll
                for (int nt = 0; nt < TC_BN / 8; nt++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        unsigned j = j0 + nt * 8 + 2 * t4 + e;
                        float x = (ok[a] && j <= lim[a]) ? sc[nt][2 * a + e] * scale2 : -INFINITY;
                        p[nt][2 * a + e] = x;
                        mt = fmaxf(mt, x);
                    }
            }
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
            float mn = fmaxf(m[a], mt);
            float corr = m[a] == -INFINITY ? 0.f : ex2(m[a] - mn);
            float rs = 0.f;
#pragma unroll
            for (int nt = 0; nt < TC_BN / 8; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    float y = mn == -INFINITY ? 0.f : ex2(p[nt][2 * a + e] - mn);
                    p[nt][2 * a + e] = y;
                    rs += y;
                }
            rs += __shfl_xor_sync(0xffffffffu, rs, 1);
            rs += __shfl_xor_sync(0xffffffffu, rs, 2);
            l[a] = l[a] * corr + rs;
            m[a] = mn;
            if (corr != 1.f) {  // the running maximum changed (multiplying by 1 changes nothing)
#pragma unroll
                for (int dt = 0; dt < ATT_HD / 8; dt++) {
                    o[dt][2 * a] *= corr;
                    o[dt][2 * a + 1] *= corr;
                }
            }
        }
        // O += P V: P (16 x 32) as A in 2 k16 steps from the score fragments; V B-fragments via ldmatrix.trans
#pragma unroll
        for (int kk = 0; kk < TC_BN / 16; kk++) {
            __half h[8], lo[8];
            const float pv8[8] = {p[2 * kk][0], p[2 * kk][1], p[2 * kk][2], p[2 * kk][3],
                                  p[2 * kk + 1][0], p[2 * kk + 1][1], p[2 * kk + 1][2], p[2 * kk + 1][3]};
#pragma unroll
            for (int e = 0; e < 8; e++) {
                h[e] = __float2half_rn(pv8[e]);
                lo[e] = __float2half_rn(pv8[e] - __half2float(h[e]));
            }
            unsigned ph[4] = {pack2(h[0], h[1]), pack2(h[2], h[3]), pack2(h[4], h[5]), pack2(h[6], h[7])};
            unsigned pl[4] = {pack2(lo[0], lo[1]), pack2(lo[2], lo[3]), pack2(lo[4], lo[5]), pack2(lo[6], lo[7])};
#pragma unroll
            for (int dp = 0; dp < ATT_HD / 16; dp++) {
                // two n8 dim tiles (2*dp, 2*dp+1) x two key halves
                const unsigned vo = (kk * 16 + (lane % 8) + ((lane / 8) % 2) * 8) * TC_LD + dp * 16 + (lane / 16) * 8;
                unsigned bh[4];
                ldsm4t(bh, Vh + vo);
#pragma unroll
                for (int h2 = 0; h2 < 2; h2++) {
                    mma16816(o[2 * dp + h2], ph, bh + 2 * h2);
                    if (PL) mma16816(o[2 * dp + h2], pl, bh + 2 * h2);
                }
                if (planes == 2) {
                    unsigned bl[4];
                    ldsm4t(bl, Vl + vo);
#pragma unroll
                    for (int h2 = 0; h2 < 2; h2++) mma16816(o[2 * dp + h2], ph, bl + 2 * h2);
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < TC_BN / 8; nt++)
#pragma unroll
            for (int c = 0; c < 4; c++) sc[nt][c] = sn[nt][c];
    }
    cp_async_wait<0>();
#pragma unroll
    for (int a = 0; a < 2; a++) {
        unsigned r = r0 + rr2[a];
        if (r >= rows) continue;
        float inv = 1.0f / l[a];
        float *dst = out + ((size_t)(kvh * rep + r / U.q_len) * T + U.q_off + r % U.q_len) * ATT_HD;
#pragma unroll
        for (int dt = 0; dt < ATT_HD / 8; dt++)
            *reinterpret_cast<float2 *>(dst + dt * 8 + 2 * t4) = make_float2(o[dt][2 * a] * inv, o[dt][2 * a + 1] * inv);
    }
}


#define ATTN_TC_ENTRY(name, qk3, pl)                                                                                  \
    extern "C" __global__ void __launch_bounds__(TC_THREADS)                                                          \
        name(const float *qkv, const __half *khl, const __half *vhl, void *out, TreeTable tab, unsigned T,            \
             unsigned NH, unsigned NKV, float scale, unsigned v_exact, unsigned out_mode) {                           \
        attn_tree_tc_body<qk3, pl>(qkv, khl, vhl, out, tab, T, NH, NKV, scale, v_exact, out_mode);                    \
    }
ATTN_TC_ENTRY(attn_tree_tc, true, true)
ATTN_TC_ENTRY(attn_tree_tc_pv1, true, false)
ATTN_TC_ENTRY(attn_tree_tc_qk1, false, true)
ATTN_TC_ENTRY(attn_tree_tc_f16, false, false)

// Explicit A/B candidates: no arithmetic shortcuts and no change to the default dispatch.
#define ATTN_TC_LAYOUT_ENTRY(name, warps, sw128)                                                                    \
    extern "C" __global__ void __launch_bounds__(warps * 32)                                                         \
        name(const float *qkv, const __half *khl, const __half *vhl, void *out, TreeTable tab, unsigned T,            \
             unsigned NH, unsigned NKV, float scale, unsigned v_exact, unsigned out_mode) {                          \
        attn_tree_tc_body<true, true, warps, sw128>(qkv, khl, vhl, out, tab, T, NH, NKV, scale, v_exact, out_mode);  \
    }
ATTN_TC_LAYOUT_ENTRY(attn_tree_tc64, 4, false)
ATTN_TC_LAYOUT_ENTRY(attn_tree_tc_sw128, 8, true)
ATTN_TC_LAYOUT_ENTRY(attn_tree_tc64_sw128, 4, true)


#define ATTN_TC_PIPE_ENTRY(name, qk3, pl)                                                                            \
    extern "C" __global__ void __launch_bounds__(TC_THREADS)                                                       \
        name(const float *qkv, const __half *khl, const __half *vhl, float *out, TreeTable tab, unsigned T,          \
             unsigned NH, unsigned NKV, float scale, unsigned v_exact) {                                           \
        attn_tree_tc_pipe_body<qk3, pl>(qkv, khl, vhl, out, tab, T, NH, NKV, scale, v_exact);                      \
    }
ATTN_TC_PIPE_ENTRY(attn_tree_tc_pipe, true, true)

// F16 forward specialization: V has no low plane and the output is f16. All products, reductions and rounding
// match the corresponding parent kernel; eliminating unreachable dtype branches shortens register live ranges.
#define ATTN_TC_STATIC_ENTRY(name, qk3, pl)                                                                        \
    extern "C" __global__ void __launch_bounds__(TC_THREADS)                                                       \
        name(const float *qkv, const __half *khl, const __half *vhl, void *out, TreeTable tab, unsigned T,           \
             unsigned NH, unsigned NKV, float scale, unsigned v_exact, unsigned out_mode) {                         \
        attn_tree_tc_body<qk3, pl, 8, false, true>(qkv, khl, vhl, out, tab, T, NH, NKV, scale, v_exact, out_mode);   \
    }
ATTN_TC_STATIC_ENTRY(attn_tree_tc_static, true, true)
ATTN_TC_STATIC_ENTRY(attn_tree_tc_qk1_static, false, true)
ATTN_TC_STATIC_ENTRY(attn_tree_tc_f16_static, false, false)

// Gemma mini Conformer: one warp computes one frame/head over at most 12 causal frames.
// Q, K, V and relative-position operands, both dot products, softmax and output stay FP32.
// This changes the reduction tree relative to separate cuBLAS calls and requires an FP32 quality gate.
extern "C" __global__ void gemma_audio_attention_f32(const float *q, const float *k, const float *v,
                                                    const float *relative, const unsigned *valid, float *out,
                                                    unsigned n) {
    const unsigned warp = threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    const unsigned job = blockIdx.x * 4 + warp;
    if (job >= n * 8) return;  // Uniform within each full warp.
    const unsigned frame = job / 8, head = job % 8;
    const unsigned first = frame > 11 ? frame - 11 : 0;
    const unsigned len = frame - first + 1;
    __shared__ float probabilities[4][12];
    float query[4];
#pragma unroll
    for (unsigned part = 0; part < 4; ++part) query[part] = q[job * 128 + lane + part * 32];
    for (unsigned j = 0; j < len; ++j) {
        const unsigned key_frame = first + j;
        const unsigned rel = 12 - (frame - key_frame);
        float content = 0.0f, position = 0.0f;
#pragma unroll
        for (unsigned part = 0; part < 4; ++part) {
            const unsigned d = lane + part * 32;
            content = fmaf(query[part], k[(key_frame * 8 + head) * 128 + d], content);
            position = fmaf(query[part], relative[(rel * 8 + head) * 128 + d], position);
        }
#pragma unroll
        for (unsigned delta = 16; delta > 0; delta /= 2) {
            content += __shfl_down_sync(0xffffffff, content, delta);
            position += __shfl_down_sync(0xffffffff, position, delta);
        }
        if (lane == 0) {
            const float score = 50.0f * tanhf((content + position) / 50.0f);
            probabilities[warp][j] = score + (valid[key_frame] ? 0.0f : -1e9f);
        }
    }
    __syncwarp();
    if (lane == 0) {
        float maximum = -INFINITY;
        for (unsigned j = 0; j < len; ++j) maximum = fmaxf(maximum, probabilities[warp][j]);
        float total = 0.0f;
        for (unsigned j = 0; j < len; ++j) {
            probabilities[warp][j] = expf(probabilities[warp][j] - maximum);
            total += probabilities[warp][j];
        }
        for (unsigned j = 0; j < len; ++j) probabilities[warp][j] /= total;
    }
    __syncwarp();
#pragma unroll
    for (unsigned part = 0; part < 4; ++part) {
        const unsigned d = lane + part * 32;
        float value = 0.0f;
        for (unsigned j = 0; j < len; ++j)
            value = fmaf(probabilities[warp][j], v[((first + j) * 8 + head) * 128 + d], value);
        out[job * 128 + d] = value;
    }
}

// Gemma: derive causal/sliding/image-group masks from absolute positions, then FP32 softmax.
// One independent block per (head, query) keeps the arithmetic independent of other prompts.
__device__ __forceinline__ float gemma_mask_value(const float *row, const unsigned *groups,
                                                 unsigned column, unsigned query, unsigned key_start,
                                                 unsigned window, unsigned group) {
    const unsigned key = key_start + column;
    const bool vision = group != 0xffffffffu && groups[key] == group;
    const bool allowed = (key <= query || vision) && (!window || query < window || key > query - window);
    return row[column] + (allowed ? 0.0f : -INFINITY);
}
extern "C" __global__ void gemma_masked_softmax_f32(const float *scores, const unsigned *groups, float *out,
                                                   unsigned queries, unsigned keys, unsigned query_start,
                                                   unsigned key_start, unsigned window, unsigned use_groups) {
    __shared__ float reduction[32];
    const size_t row = blockIdx.x;
    const unsigned query = query_start + row % queries;
    const unsigned group = use_groups && window ? groups[query] : 0xffffffffu;
    const float *x = scores + row * keys;
    float *y = out + row * keys;
    float maximum = -INFINITY;
    for (unsigned j = threadIdx.x; j < keys; j += blockDim.x)
        maximum = fmaxf(maximum, gemma_mask_value(x, groups, j, query, key_start, window, group));
    maximum = block_reduce<true>(maximum, reduction);
    float sum = 0.0f;
    for (unsigned j = threadIdx.x; j < keys; j += blockDim.x) {
        const float value = expf(gemma_mask_value(x, groups, j, query, key_start, window, group) - maximum);
        y[j] = value;
        sum += value;
    }
    sum = block_reduce<false>(sum, reduction);
    const float inverse = 1.0f / sum;
    for (unsigned j = threadIdx.x; j < keys; j += blockDim.x) y[j] *= inverse;
}

// Same FP32 mask, reductions and exp as above, with one final half-precision rounding. Recompute exp
// instead of materializing an intermediate FP32 probability matrix before a separate cast kernel.
template <typename T>
__device__ void qwen35_masked_softmax(const float *scores, const unsigned *groups, T *out,
                                     unsigned queries, unsigned keys, unsigned query_start,
                                     unsigned key_start, unsigned window, unsigned use_groups) {
    __shared__ float reduction[32];
    const size_t row = blockIdx.x;
    const unsigned query = query_start + row % queries;
    const unsigned group = use_groups && window ? groups[query] : 0xffffffffu;
    const float *x = scores + row * keys;
    float maximum = -INFINITY;
    for (unsigned j = threadIdx.x; j < keys; j += blockDim.x)
        maximum = fmaxf(maximum, gemma_mask_value(x, groups, j, query, key_start, window, group));
    maximum = block_reduce<true>(maximum, reduction);
    float sum = 0.0f;
    for (unsigned j = threadIdx.x; j < keys; j += blockDim.x)
        sum += expf(gemma_mask_value(x, groups, j, query, key_start, window, group) - maximum);
    sum = block_reduce<false>(sum, reduction);
    const float inverse = 1.0f / sum;
    for (unsigned j = threadIdx.x; j < keys; j += blockDim.x) {
        const float value = expf(gemma_mask_value(x, groups, j, query, key_start, window, group) - maximum);
        out[row * keys + j] = from_f<T>(__fmul_rn(value, inverse));
    }
}
#define QWEN35_SOFTMAX(T, S) \
extern "C" __global__ void qwen35_masked_softmax_##S(const float *scores, const unsigned *groups, T *out, \
    unsigned queries, unsigned keys, unsigned query_start, unsigned key_start, unsigned window, unsigned use_groups) { \
    qwen35_masked_softmax(scores, groups, out, queries, keys, query_start, key_start, window, use_groups); \
}
QWEN35_SOFTMAX(__half, f16)
QWEN35_SOFTMAX(__nv_bfloat16, bf16)

// Thinking-only BF16 entries are isolated so adding the profile cannot alter old template instantiations.
// The projection epilogue already applied the bias. Retain the unused pointer in the qkv/SiLU ABI only.
extern "C" __global__ void silu_mul_tb_bf16(const __nv_bfloat16 *gu, const __nv_bfloat16 *, __nv_bfloat16 *out,
                                            unsigned I, unsigned total) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    unsigned m = id / I, i = id % I;
    float g = to_f(gu[(size_t)m * 2 * I + i]);
    float u = to_f(gu[(size_t)m * 2 * I + I + i]);
    out[id] = from_f<__nv_bfloat16>((g / (1.0f + expf(-g))) * u);
}

extern "C" __global__ void silu_mul8_tb_bf16(const __nv_bfloat16 *gu, const __nv_bfloat16 *, __nv_bfloat16 *out,
                                             unsigned I, unsigned total8) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total8) return;
    unsigned m = id / (I / 8), i = (id % (I / 8)) * 8;
    uint4 gv = *reinterpret_cast<const uint4 *>(gu + (size_t)m * 2 * I + i);
    uint4 uv = *reinterpret_cast<const uint4 *>(gu + (size_t)m * 2 * I + I + i);
    const __nv_bfloat16 *g8 = reinterpret_cast<const __nv_bfloat16 *>(&gv);
    const __nv_bfloat16 *u8 = reinterpret_cast<const __nv_bfloat16 *>(&uv);
    uint4 ov;
    __nv_bfloat16 *o8 = reinterpret_cast<__nv_bfloat16 *>(&ov);
#pragma unroll
    for (int e = 0; e < 8; e++) {
        float g = to_f(g8[e]), u = to_f(u8[e]);
        o8[e] = from_f<__nv_bfloat16>((g / (1.0f + expf(-g))) * u);
    }
    *reinterpret_cast<uint4 *>(out + (size_t)m * I + i) = ov;
}

// C3': mid writes s0 as f32; end writes the residual as BF16. Both normalize the unrounded f32 sum.
template <typename RI, typename RO>
__device__ void think_residual_rmsnorm(const RI *x, const __nv_bfloat16 *y, const __nv_bfloat16 *alpha,
                                      RO *xo, __nv_bfloat16 *no, unsigned H, float eps) {
    const int row = blockIdx.x, tid = threadIdx.x, bs = blockDim.x;
    float tmp = 0.0f;
    for (int col = tid; col < H; col += bs) {
        size_t i = (size_t)row * H + col;
        float v = to_f(x[i]) + to_f(y[i]);
        xo[i] = from_f<RO>(v);
        tmp += v * v;
    }
    tmp = warp_sum_xor(tmp);
    if (bs > 32) {
        __shared__ float s_sum[32];
        int warp_id = tid / 32, lane_id = tid % 32;
        if (lane_id == 0) s_sum[warp_id] = tmp;
        __syncthreads();
        tmp = warp_sum_xor(s_sum[lane_id]);
    }
    const float scale = rsqrtf(tmp / H + eps);
    for (int col = tid; col < H; col += bs) {
        size_t i = (size_t)row * H + col;
        float v = to_f(x[i]) + to_f(y[i]);
        no[i] = from_f<__nv_bfloat16>(scale * v * to_f(alpha[col]));
    }
}

extern "C" __global__ void residual_rmsnorm_tb_mid_bf16(const __nv_bfloat16 *r, const __nv_bfloat16 *o,
    const __nv_bfloat16 *alpha, float *s0, __nv_bfloat16 *normed, unsigned H, unsigned M, float eps) {
    think_residual_rmsnorm(r, o, alpha, s0, normed, H, eps);
}

extern "C" __global__ void residual_rmsnorm_tb_end_bf16(const float *s0, const __nv_bfloat16 *d,
    const __nv_bfloat16 *alpha, __nv_bfloat16 *out, unsigned H, unsigned M, float eps) {
    think_residual_rmsnorm(s0, d, alpha, out, out + (size_t)M * H, H, eps);
}

extern "C" __global__ void qkv_rope_tb_bf16(const __nv_bfloat16 *qkv, const __nv_bfloat16 *, const float *cs,
    float *out, unsigned B, unsigned L, unsigned NH, unsigned NKV, unsigned HD, __half *hl, unsigned flags) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned hd2 = HD / 2, heads = NH + 2 * NKV;
    if (id >= B * L * heads * hd2) return;
    unsigned d = id % hd2, t = id / hd2, j = t % heads;
    t /= heads;
    unsigned l = t % L, b = t / L;
    size_t row = (size_t)(b * L + l) * heads * HD;
    unsigned col = j * HD;
    float x1 = to_f(qkv[row + col + d]), x2 = to_f(qkv[row + col + d + hd2]);
    float y1 = x1, y2 = x2;
    if (j < NH + NKV) {
        unsigned ci = (b * L + l) * hd2 + d;
        float c = cs[ci], s = cs[B * L * hd2 + ci];
        y1 = rt<__nv_bfloat16>(x1 * c - x2 * s);
        y2 = rt<__nv_bfloat16>(x2 * c + x1 * s);
    }
    size_t base;
    unsigned hh, nh;
    if (j < NH) { base = 0; hh = j; nh = NH; }
    else if (j < NH + NKV) { base = (size_t)B * NH * L * HD; hh = j - NH; nh = NKV; }
    else { base = (size_t)B * (NH + NKV) * L * HD; hh = j - NH - NKV; nh = NKV; }
    size_t o = base + ((size_t)(b * nh + hh) * L + l) * HD + d;
    if (j < NH || !(flags & QR_NO_KV32)) { out[o] = y1; out[o + hd2] = y2; }
    if (j >= NH && (flags & QR_HILO)) {
        const size_t nk = (size_t)B * NKV * L * HD, i = o - (size_t)B * NH * L * HD;
        const bool isv = i >= nk;
        __half *hi = hl + (isv ? nk + i : i);
        __half h1 = __float2half_rn(y1), h2 = __float2half_rn(y2);
        hi[0] = h1; hi[hd2] = h2;
        if (!isv || (flags & QR_VLO)) {
            hi[nk] = __float2half_rn(y1 - __half2float(h1));
            hi[nk + hd2] = __float2half_rn(y2 - __half2float(h2));
        }
    }
}

// Four signed bytes per word, packed from the same Had.16.3 matrix as the host decoder.
struct U1Signs {
    int column[4][16];
};

template <typename T>
__device__ __forceinline__ void gemma_u1(const unsigned *codes, const __half *scales, T *out,
                                         unsigned pairs, const U1Signs &signs) {
    const unsigned pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= pairs) return;
    const unsigned group = pair / 16, col = pair % 16;
    // Subtracting 8 from each nibble contributes -128 to column zero.
    // Every other column has eight +1 and eight -1 coefficients.
    int lo = col == 0 ? -128 : 0, hi = lo;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned q = codes[4 * group + i];
        const int sign = signs.column[i][col];
        lo = __dp4a(int(q & 0x0f0f0f0f), sign, lo);
        hi = __dp4a(int((q >> 4) & 0x0f0f0f0f), sign, hi);
    }
    // As in the host decoder, scale the exact integer sums in FP32 and round once.
    const float scale = to_f(scales[group]) * 0.25f;
    out[group * 32 + col]      = from_f<T>(float(lo) * scale);
    out[group * 32 + col + 16] = from_f<T>(float(hi) * scale);
}

extern "C" __global__ void gemma_u1_bf16(const unsigned *codes, const __half *scales, __nv_bfloat16 *out,
                                         unsigned pairs, const __grid_constant__ U1Signs signs) {
    gemma_u1(codes, scales, out, pairs, signs);
}

extern "C" __global__ void gemma_u1_f16(const unsigned *codes, const __half *scales, __half *out,
                                        unsigned pairs, const __grid_constant__ U1Signs signs) {
    gemma_u1(codes, scales, out, pairs, signs);
}

extern "C" __global__ void gemma_u1_f32(const unsigned *codes, const __half *scales, float *out,
                                       unsigned pairs, const __grid_constant__ U1Signs signs) {
    gemma_u1(codes, scales, out, pairs, signs);
}

// U1 W4A16: rotate activations once, then decode weights only in the B fragments.
// As in mma16816, each lane owns two adjacent columns of two rows eight apart.
__device__ __forceinline__ void u1_mma(float *c, uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ unsigned u1_pair(float x, float y) {
    unsigned pair;
    // PTX places the second source in the low half.
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(y), "f"(x));
    return pair;
}

struct U1Rotation {
    unsigned short negative[16];
};

__device__ __forceinline__ unsigned u1_sign_pair(unsigned mask) {
    // BF16 0.25, with the two signs from a row of Had.16.3.
    return 0x3e803e80u | ((mask & 1u) << 15) | ((mask & 2u) << 30);
}

// One warp per 16x16 tile. Store the BF16 result in the register order of the
// GEMM's A operand: [ceil(M/16), K/16, 32 lanes] of uint4, with zero row padding.
extern "C" __global__ void gemma_u1_rotate_bf16(const unsigned *x, uint4 *rotated, unsigned m, unsigned k,
                                                const __grid_constant__ U1Rotation rotation) {
    const unsigned tile = blockIdx.x * 4 + threadIdx.x / 32;
    const unsigned tiles_k = k / 16;
    const unsigned row0 = (tile / tiles_k) * 16;
    if (row0 >= m) return;
    const unsigned lane = threadIdx.x % 32, row = lane / 4, pair = lane % 4;
    const unsigned col = (tile % tiles_k) * 8 + pair;
    uint4 a = {};
    if (row0 + row < m) {
        const unsigned at = (row0 + row) * (k / 2) + col;
        a.x = x[at];
        a.z = x[at + 4];
    }
    if (row0 + row + 8 < m) {
        const unsigned at = (row0 + row + 8) * (k / 2) + col;
        a.y = x[at];
        a.w = x[at + 4];
    }
    // X @ R^T selects one row of R per output channel.
    float lo[4] = {}, hi[4] = {};
    const unsigned r0 = rotation.negative[row] >> (pair * 2);
    const unsigned r1 = rotation.negative[row + 8] >> (pair * 2);
    u1_mma(lo, a, make_uint2(u1_sign_pair(r0), u1_sign_pair(r0 >> 8)));
    u1_mma(hi, a, make_uint2(u1_sign_pair(r1), u1_sign_pair(r1 >> 8)));
    rotated[tile * 32 + lane] = make_uint4(u1_pair(lo[0], lo[1]), u1_pair(lo[2], lo[3]),
                                           u1_pair(hi[0], hi[1]), u1_pair(hi[2], hi[3]));
}

// Two consecutive bytes contain one pair for each half of a 32-weight group.
template <bool HalfScale>
__device__ __forceinline__ unsigned u1_weight_pair(unsigned bytes, __half scale) {
    const unsigned x = bytes & 15, y = (bytes >> 8) & 15;
    if constexpr (HalfScale) {
        // Compact's aligned path uses an FP16 product before rounding to BF16.
        // 0x6400 | digit is exactly 1024 + digit in FP16.
        const __half2 digits = __halves2half2(__ushort_as_half(0x6400 | x), __ushort_as_half(0x6400 | y));
        const __half2 signed_q = __hsub2(digits, __float2half2_rn(1032.f));
        const float2 w = __half22float2(__hmul2(signed_q, __half2half2(scale)));
        return u1_pair(w.x, w.y);
    } else {
        const float s = __half2float(scale);
        return u1_pair(float(int(x) - 8) * s, float(int(y) - 8) * s);
    }
}

// Four warps share the rotated A tiles. A group has 16 bytes of packed B
// per output column. Keep the codes packed in shared memory across both dots.
template <unsigned MT, unsigned Groups>
struct U1Tile {
    uint4 a[MT][2 * Groups][32];
    unsigned short q[Groups][64][8];
};

template <unsigned MT, unsigned Groups>
__device__ __forceinline__ void u1_copy(U1Tile<MT, Groups> &dst, const uint4 *rotated, const uint4 *codes,
                                        unsigned m, unsigned n, unsigned ng, unsigned first) {
    const unsigned tid = threadIdx.x;
#pragma unroll
    for (unsigned base = 0; base < MT * 2 * Groups; base += 4) {
        const unsigned tile = base + tid / 32;
        const unsigned r = tile / (2 * Groups), col = tile % (2 * Groups), lane = tid % 32;
        const unsigned mr = blockIdx.y * MT + r, kc = first * 2 + col;
        const bool valid = mr * 16 < m && kc < 2 * ng;
        const unsigned at = (mr * (2 * ng) + kc) * 32 + lane;
        cp_async16(&dst.a[r][col][lane], valid ? rotated + at : rotated, valid ? 16 : 0);
    }
#pragma unroll
    for (unsigned base = 0; base < 64 * Groups; base += 128) {
        const unsigned i = base + tid;
        const unsigned col = i / Groups, g = i % Groups;
        const unsigned nc = blockIdx.x * 64 + col, kg = first + g;
        const bool valid = nc < n && kg < ng;
        cp_async16(dst.q[g][col], valid ? codes + nc * ng + kg : codes, valid ? 16 : 0);
    }
    cp_async_commit();
}

template <unsigned MT, unsigned Groups, bool HalfScale>
__device__ __forceinline__ void u1_gemm(const uint4 *rotated, const uint4 *codes, const __half *scales,
                                        __nv_bfloat16 *out, unsigned m, unsigned n, unsigned k) {
    __shared__ U1Tile<MT, Groups> tiles[2];
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = lane / 4, pair = lane % 4;
    const unsigned ng = k / 32, col0 = blockIdx.x * 64 + warp * 16;
    float acc[MT][2][4] = {};
    u1_copy(tiles[0], rotated, codes, m, n, ng, 0);
    for (unsigned first = 0; first < ng; first += Groups) {
        const unsigned slot = (first / Groups) % 2;
        const auto &tile = tiles[slot];
        __half scale[Groups][2];
#pragma unroll
        for (unsigned g = 0; g < Groups; ++g) {
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                const unsigned col = col0 + j * 8 + row;
                scale[g][j] = col < n && first + g < ng ? scales[col * ng + first + g] : __ushort_as_half(0);
            }
        }
        cp_async_wait<0>();
        // All copies into this slot and all reads of the other slot must finish
        // before any warp reads this tile or overwrites the preceding one.
        __syncthreads();
        if (first + Groups < ng)
            u1_copy(tiles[slot ^ 1], rotated, codes, m, n, ng, first + Groups);

        // Triton consumes all low nibbles of the K tile before the high nibbles.
#pragma unroll
        for (unsigned part = 0; part < 2; ++part) {
#pragma unroll
            for (unsigned g = 0; g < Groups; ++g) {
                uint2 b[2];
#pragma unroll
                for (unsigned j = 0; j < 2; ++j) {
                    const unsigned short *q = tile.q[g][warp * 16 + j * 8 + row];
                    b[j].x = u1_weight_pair<HalfScale>(q[pair] >> (part * 4), scale[g][j]);
                    b[j].y = u1_weight_pair<HalfScale>(q[pair + 4] >> (part * 4), scale[g][j]);
                }
#pragma unroll
                for (unsigned i = 0; i < MT; ++i) {
                    const uint4 a = tile.a[i][2 * g + part][lane];
                    u1_mma(acc[i][0], a, b[0]);
                    u1_mma(acc[i][1], a, b[1]);
                }
            }
        }
    }

#pragma unroll
    for (unsigned i = 0; i < MT; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
#pragma unroll
            for (unsigned e = 0; e < 4; ++e) {
                const unsigned r = (blockIdx.y * MT + i) * 16 + row + (e / 2) * 8;
                const unsigned c = col0 + j * 8 + pair * 2 + e % 2;
                if (r < m && c < n) out[(size_t)r * n + c] = __float2bfloat16_rn(acc[i][j][e]);
            }
        }
    }
}

#define U1_GEMM(NAME, MT, GROUPS, HALF_SCALE)                                                                         \
    extern "C" __global__ void gemma_u1_gemm_##NAME(                                                                 \
        const uint4 *rotated, const uint4 *codes, const __half *scales, __nv_bfloat16 *out,                           \
        unsigned m, unsigned n, unsigned k) {                                                                           \
        u1_gemm<MT, GROUPS, HALF_SCALE>(rotated, codes, scales, out, m, n, k);                                         \
    }
U1_GEMM(edge_16, 1, 2, false)
U1_GEMM(edge_64, 4, 2, false)
U1_GEMM(compact_16, 1, 4, true)
U1_GEMM(compact_64, 4, 4, true)
U1_GEMM(compact_fp32_scale_16, 1, 4, false)
U1_GEMM(compact_fp32_scale_64, 4, 4, false)
#undef U1_GEMM

#include "gemma/moe/compact.cuh"
#include "gemma/moe/attention.cuh"
#include "gemma/compact_norm.cuh"
#include "gemma/omni.cuh"
#include "gemma/w8a16.cuh"
