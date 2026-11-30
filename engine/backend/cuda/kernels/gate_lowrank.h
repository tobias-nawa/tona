// The learned gate (gate_sidecar.h): router logits += B * (A * x), a rank-r correction of the stale gate. Two kernels,
// both with a fixed order of the sums, so the candidates are the same on every run.
#pragma once
#include <cuda_fp16.h>

namespace tona::cuda::kern {

// t[b][j] = sum_k A[j][k] * x[b][k]; one block per (j, b)
static __global__ void k_gate_project(const __half* a, const float* x, float* t, int d, int rank) {
    const int j = blockIdx.x, b = blockIdx.y;
    const __half* row = a + static_cast<size_t>(j) * d;
    const float* xr = x + static_cast<size_t>(b) * d;
    float acc = 0.0f;
    for (int k = threadIdx.x; k < d; k += blockDim.x) acc += __half2float(row[k]) * xr[k];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    __shared__ float part[32];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < static_cast<int>(blockDim.x >> 5); ++w) s += part[w];
        t[static_cast<size_t>(b) * rank + j] = s;
    }
}

// logits[b][e] += sum_j B[e][j] * t[b][j]; one block per token
static __global__ void k_gate_expand(const __half* bm, const float* t, float* logits, int n_expert, int rank) {
    const int b = blockIdx.x;
    const float* tb = t + static_cast<size_t>(b) * rank;
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        const __half* row = bm + static_cast<size_t>(e) * rank;
        float acc = 0.0f;
        for (int j = 0; j < rank; ++j) acc += __half2float(row[j]) * tb[j];
        logits[static_cast<size_t>(b) * n_expert + e] += acc;
    }
}

}  // namespace tona::cuda::kern
