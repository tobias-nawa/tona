// Row-independent small GEMM for prefill: C[M, N] = A[M, K] * W[N, K]^T with FP16 inputs and one fixed FP32 sum order
// per output, whatever M is. cuBLASLt picks kernels for thin shapes (N <= 64) whose sum order changes with M, which
// made a prompt cut at another token leave another state (docs/use/prompt-cache.md); these shapes are tiny (DeltaNet
// beta and alpha), so the fixed order costs nothing measurable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>

namespace tona::cuda::kern {

constexpr int kRowsTok = 4;    // tokens per block: one read of a weight row serves all of them
constexpr int kRowsMaxN = 64;  // thinner shapes take this kernel
constexpr size_t kRowsSmemMax = 48 * 1024;

struct RowsGemm {
    const __half* a;  // [m, k]
    const __half* w;  // [n, k]
    float* c;         // [m, n]
    int m, n, k;
};

static __global__ void k_gemm_rows_nt(RowsGemm g) {
    const __half* __restrict__ a = g.a;
    const __half* __restrict__ w = g.w;
    float* __restrict__ c = g.c;
    const int m = g.m, n = g.n, k = g.k;
    extern __shared__ __half2 s_a[];
    const int t0 = blockIdx.x * kRowsTok;
    const int nt = min(kRowsTok, m - t0);
    const int k2 = k / 2;
    const __half2* src = reinterpret_cast<const __half2*>(a + static_cast<size_t>(t0) * k);
    for (int i = threadIdx.x; i < nt * k2; i += blockDim.x) s_a[i] = src[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int o = warp; o < n; o += nw) {
        const __half2* wr = reinterpret_cast<const __half2*>(w + static_cast<size_t>(o) * k);
        float acc[kRowsTok] = {};
        for (int i = lane; i < k2; i += 32) {
            const float2 wv = __half22float2(wr[i]);
#pragma unroll
            for (int t = 0; t < kRowsTok; ++t) {
                if (t >= nt) break;
                const float2 x = __half22float2(s_a[t * k2 + i]);
                acc[t] = fmaf(wv.x, x.x, acc[t]);
                acc[t] = fmaf(wv.y, x.y, acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < kRowsTok; ++t) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
        }
        if (lane == 0) {
            for (int t = 0; t < nt; ++t) c[static_cast<size_t>(t0 + t) * n + o] = acc[t];
        }
    }
}

// False when the shape does not fit (odd K, too much shared memory): the caller takes cuBLASLt
inline bool launch_gemm_rows_nt(const RowsGemm& g, cudaStream_t st) {
    const size_t smem = static_cast<size_t>(kRowsTok) * g.k * sizeof(__half);
    if (g.n > kRowsMaxN || (g.k & 1) != 0 || smem > kRowsSmemMax) return false;
    k_gemm_rows_nt<<<(g.m + kRowsTok - 1) / kRowsTok, 256, smem, st>>>(g);
    return true;
}

}  // namespace tona::cuda::kern
