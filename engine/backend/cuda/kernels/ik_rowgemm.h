// Float GEMM for the small matrices of the wide passes (the router, and the BF16 projections of the relative bias, the
// sink and the convolution gates: a few hundred rows against thousands of tokens): y[t][r] = sum_k w[r][k] x[t][k],
// SIMT with float sums. A block takes 128 rows and 8 tokens (or 64 rows and 16); the rows and the inputs go through
// shared memory in chunks of 64 values, so every weight row is read once per 8 tokens instead of once per token (the
// narrow matvec reads it per token). The sums are in another order than the narrow kernels': a wide pass differs from
// them in the last bits.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tona::cuda {

constexpr int kIkRowTok = 8, kIkRowK = 64, kIkRowStride = kIkRowK + 4, kIkRowRows = 128;

struct IkRowShape {
    int d, rows, n_tok;
};

// Partial sums of a split-K launch: blockIdx.z sums its own range of k and writes it here, k_ik_rowgemm_sum adds the
// parts in order. Launches run one after another on the stream, so one buffer serves all of them.
constexpr int64_t kIkRowPartFloats = 4 << 20;
static __device__ float g_ik_row_part[kIkRowPartFloats];

inline bool ik_rowgemm_supported(int d) { return d % kIkRowK == 0; }

// 8 weights of a row from global memory to shared floats
template <bool Bf16>
__device__ __forceinline__ void ik_row_load(const void* w, int64_t at, float* dst) {
    if constexpr (Bf16) {
        const uint4 v = *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(w) + at);
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
        for (int j = 0; j < 4; ++j) {
            dst[2 * j] = __uint_as_float(u[j] << 16);
            dst[2 * j + 1] = __uint_as_float(u[j] & 0xFFFF0000u);
        }
    } else {
        const float4* p = reinterpret_cast<const float4*>(static_cast<const float*>(w) + at);
        *reinterpret_cast<float4*>(dst) = p[0];
        *reinterpret_cast<float4*>(dst + 4) = p[1];
    }
}

// grid (ceil(rows / (128 / SPLIT)), ceil(n_tok / (8 SPLIT))), 128 threads: SPLIT = 2 for matrices of up to 64 rows (two
// groups of 64 threads take 8 tokens each, no thread idles)
template <bool Bf16, int SPLIT>
static __global__ void k_ik_rowgemm(const void* w, const float* x, float* y, IkRowShape sh) {
    const int kt = sh.d / kIkRowK / gridDim.z;  // k tiles per split
    if (gridDim.z > 1) y = g_ik_row_part + (int64_t)blockIdx.z * sh.n_tok * sh.rows;
    constexpr int kRows = kIkRowRows / SPLIT, kToks = kIkRowTok * SPLIT;
    __shared__ __align__(16) float w_s[kRows * kIkRowStride];
    __shared__ __align__(16) float x_s[kToks * kIkRowK];
    const int r0 = blockIdx.x * kRows, t0 = blockIdx.y * kToks, r = threadIdx.x % kRows, tg = threadIdx.x / kRows;
    float acc[kIkRowTok] = {};
    for (int k0 = blockIdx.z * kt * kIkRowK; k0 < (blockIdx.z + 1) * kt * kIkRowK; k0 += kIkRowK) {
        for (int i = threadIdx.x; i < kRows * (kIkRowK / 8); i += blockDim.x) {
            const int row = i / (kIkRowK / 8), c8 = (i % (kIkRowK / 8)) * 8;
            float* dst = &w_s[row * kIkRowStride + c8];
            if (r0 + row < sh.rows)
                ik_row_load<Bf16>(w, (int64_t)(r0 + row) * sh.d + k0 + c8, dst);
            else
                *reinterpret_cast<float4*>(dst) = *reinterpret_cast<float4*>(dst + 4) = float4{0, 0, 0, 0};
        }
        for (int i = threadIdx.x; i < kToks * (kIkRowK / 4); i += blockDim.x) {
            const int t = i / (kIkRowK / 4), c4 = (i % (kIkRowK / 4)) * 4;
            float4 v{0, 0, 0, 0};
            if (t0 + t < sh.n_tok) v = *reinterpret_cast<const float4*>(x + (int64_t)(t0 + t) * sh.d + k0 + c4);
            *reinterpret_cast<float4*>(&x_s[t * kIkRowK + c4]) = v;
        }
        __syncthreads();
        for (int k = 0; k < kIkRowK; k += 4) {
            const float4 wv = *reinterpret_cast<const float4*>(&w_s[r * kIkRowStride + k]);
#pragma unroll
            for (int t = 0; t < kIkRowTok; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(&x_s[(tg * kIkRowTok + t) * kIkRowK + k]);
                acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
            }
        }
        __syncthreads();
    }
    if (r0 + r >= sh.rows) return;
    for (int t = 0; t < kIkRowTok; ++t) {
        const int tok = t0 + tg * kIkRowTok + t;
        if (tok < sh.n_tok) y[(int64_t)tok * sh.rows + r0 + r] = acc[t];
    }
}

static __global__ void k_ik_rowgemm_sum(float* y, int64_t n, int parts) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = g_ik_row_part[i];
    for (int z = 1; z < parts; ++z) a += g_ik_row_part[z * n + i];
    y[i] = a;
}

// Number of k ranges: a grid under two waves of blocks leaves SMs idle while every block walks all of k, so k is cut
// (into parts of whole 64-value tiles that divide it evenly) until there are about two blocks per SM
inline int ik_rowgemm_splits(int blocks, const IkRowShape& sh) {
    static const int sms = [] {
        int dev = 0, n = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        return n;
    }();
    const int tiles = sh.d / kIkRowK;
    int best = 1;
    for (int z = 2; z <= 8; ++z)
        if (tiles % z == 0 && blocks * (z - 1) < 2 * sms && (int64_t)z * sh.n_tok * sh.rows <= kIkRowPartFloats)
            best = z;
    return best;
}

template <bool Bf16>
inline void launch_ik_rowgemm(const void* w, const float* x, float* y, IkRowShape sh, cudaStream_t s) {
    const bool narrow_rows = sh.rows <= kIkRowRows / 2;
    const int bx = narrow_rows ? (sh.rows + 63) / 64 : (sh.rows + kIkRowRows - 1) / kIkRowRows;
    const int by =
        narrow_rows ? (sh.n_tok + 2 * kIkRowTok - 1) / (2 * kIkRowTok) : (sh.n_tok + kIkRowTok - 1) / kIkRowTok;
    const int parts = ik_rowgemm_splits(bx * by, sh);
    const dim3 grid(bx, by, parts);
    if (narrow_rows)
        k_ik_rowgemm<Bf16, 2><<<grid, 128, 0, s>>>(w, x, y, sh);
    else
        k_ik_rowgemm<Bf16, 1><<<grid, 128, 0, s>>>(w, x, y, sh);
    if (parts > 1) {
        const int64_t n = (int64_t)sh.n_tok * sh.rows;
        k_ik_rowgemm_sum<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(y, n, parts);
    }
}

}  // namespace tona::cuda
