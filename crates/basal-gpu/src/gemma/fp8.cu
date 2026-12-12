// Cortex RowFP8Linear. Both weights and activations are row-major BF16 before quantization.
#include <cuda_bf16.h>
#include <cuda_fp8.h>

// One block of 256 threads per row. Each word contains two adjacent BF16 values.
extern "C" __global__ void __launch_bounds__(256)
gemma_fp8_quantize(const unsigned *input, unsigned short *codes, float *scales, unsigned k) {
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const size_t base = (size_t)blockIdx.x * (k / 2);
    __shared__ unsigned maxima[8];
    __shared__ float scale;

    // Positive BF16 encodings are ordered by magnitude, with NaNs above infinity.
    unsigned bits = 0;
    for (unsigned j = tid; j < k / 2; j += 256) {
        unsigned pair = input[base + j];
        bits = max(bits, max(pair & 0x7fffu, (pair >> 16) & 0x7fffu));
    }
    bits = __reduce_max_sync(0xffffffffu, bits);
    if (lane == 0) maxima[warp] = bits;
    __syncthreads();
    if (warp == 0) {
        bits = __reduce_max_sync(0xffffffffu, lane < 8 ? maxima[lane] : 0u);
        if (lane == 0) {
            float peak = __uint_as_float(bits << 16);
            // A NaN in the input invalidates the entire row, as in _quant_rowfp8_k.
            scale = __fdiv_rn(peak < 1e-12f ? 1e-12f : peak, 448.0f);
            scales[blockIdx.x] = scale;
        }
    }
    __syncthreads();
    for (unsigned j = tid; j < k / 2; j += 256) {
        unsigned pair = input[base + j];
        float2 v = make_float2(__fdiv_rn(__uint_as_float(pair << 16), scale),
                               __fdiv_rn(__uint_as_float(pair & 0xffff0000u), scale));
        codes[base + j] = __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3);
    }
}

// Shared tiles have 64 rows of four 16-byte chunks. Spread each group of eight rows
// over all 32 banks for ldmatrix, using the same permutation on write and read.
__device__ __forceinline__ unsigned at(unsigned row, unsigned chunk) {
    return row * 64 + (chunk ^ ((row >> 1) & 3)) * 16;
}

__device__ __forceinline__ void stage(unsigned char *dst, const unsigned char *src,
                                      unsigned first, unsigned rows, unsigned k0, unsigned k) {
    unsigned chunk = threadIdx.x % 4, col = k0 + chunk * 16;
#pragma unroll
    for (unsigned part = 0; part < 2; ++part) {
        unsigned r = threadIdx.x / 4 + part * 32;
        unsigned row = first + r;
        bool valid = row < rows && col < k;
        const unsigned char *p = valid ? src + (size_t)row * k + col : src;
        unsigned addr = (unsigned)__cvta_generic_to_shared(dst + at(r, chunk));
        // K is a multiple of 16. Zero-fill complete missing chunks at any tile edge.
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(addr), "l"(p), "r"(valid ? 16u : 0u) : "memory");
    }
}

// Four 8x8 matrices of FP8 pairs. For A the chunks are (low rows, high rows) for
// each K half. For B, transposed from row-major W, both K halves of one 8-column
// group must be consecutive registers of the same MMA.
__device__ __forceinline__ void load4(unsigned *r, const unsigned char *src) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(src);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void mma(float *c, const unsigned *a, const unsigned *b) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// X[M,K] @ W[N,K]^T. Four warps, each computing 32 x 32. The next K tile
// is copied while the current tile is consumed. No global FP32 intermediate.
extern "C" __global__ void __launch_bounds__(128)
gemma_fp8_mm(const unsigned char *x, const float *xs, const unsigned char *w, const float *ws,
             __nv_bfloat162 *out, unsigned m, unsigned n, unsigned k) {
    __shared__ __align__(16) unsigned char tiles[2][2][64 * 64];
    const unsigned m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned wm = (warp / 2) * 32, wn = (warp % 2) * 32;
    float acc[2][4][4] = {};
    stage(tiles[0][0], x, m0, m, 0, k);
    stage(tiles[0][1], w, n0, n, 0, k);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    for (unsigned k0 = 0; k0 < k; k0 += 64) {
        unsigned slot = (k0 / 64) & 1;
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();  // All reads of the previous slot also precede its reuse.
        if (k0 + 64 < k) {
            stage(tiles[slot ^ 1][0], x, m0, m, k0 + 64, k);
            stage(tiles[slot ^ 1][1], w, n0, n, k0 + 64, k);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
#pragma unroll
        for (unsigned kk = 0; kk < 4; kk += 2) {
            unsigned a[2][4], b[2][4];
#pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                load4(a[i], tiles[slot][0] + at(wm + i * 16 + lane % 16, kk + lane / 16));
                load4(b[i], tiles[slot][1] + at(wn + i * 16 + lane % 8 + (lane / 16) * 8, kk + (lane / 8) % 2));
            }
#pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    mma(acc[i][j], a[i], b[j / 2] + (j % 2) * 2);
                }
            }
        }
    }
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        unsigned col = n0 + wn + j * 8 + (lane % 4) * 2;
        if (col >= n) continue;
        float left = ws[col], right = ws[col + 1];
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            unsigned row = m0 + wm + i * 8 + lane / 4;
            if (row < m) {
                const float *p = acc[i / 2][j] + (i % 2) * 2;
                float s = xs[row];
                out[((size_t)row * n + col) / 2] = __floats2bfloat162_rn(p[0] * s * left, p[1] * s * right);
            }
        }
    }
}
