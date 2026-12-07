// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Helpers shared by the Inkling kernels.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"

namespace tona::cuda {

// Sum of one double per thread over the block (warp shuffles, then the warps in order: deterministic); smem holds one
// double per warp. Every thread gets the total.
__device__ inline double ik_block_sum(double v, double* smem) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    double t = 0;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) t += smem[w];
    __syncthreads();
    return t;
}

// Two independent block sums in one pass: each is exactly what ik_block_sum returns (same shuffles, same order of the
// warps), but the two share the barriers. smem holds 2 doubles per warp.
__device__ inline void ik_block_sum2(double& a, double& b, double* smem) {
    const int nw = (int)(blockDim.x >> 5);
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, o);
        b += __shfl_down_sync(0xffffffffu, b, o);
    }
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = a, smem[nw + (threadIdx.x >> 5)] = b;
    __syncthreads();
    double ta = 0, tb = 0;
    for (int w = 0; w < nw; ++w) ta += smem[w], tb += smem[nw + w];
    __syncthreads();
    a = ta, b = tb;
}

// Float sum of squares of p[start], p[start + stride], ... below d, in that order (a sequential fused chain, as a plain
// loop gives it), with the loads of U values issued together: the loop carried chain alone cost one L2 latency per
// value
template <int U>
__device__ inline float ik_sumsq(const float* p, int d, int start, int stride) {
    float acc = 0.0f;
    for (int i0 = start; i0 < d; i0 += stride * U) {
        float v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = i0 + u * stride < d ? p[i0 + u * stride] : 0.0f;
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (i0 + u * stride < d) acc += v[u] * v[u];
    }
    return acc;
}

// Brings the cache line of p into L2 without blocking the thread (the weights of a kernel that follows)
__device__ inline void ik_prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// The same in float, for the wide passes: the double units of this GPU are 1/64 of the float ones
__device__ inline float ik_block_sum_f(float v, float* smem) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) t += smem[w];
    __syncthreads();
    return t;
}

// One warp holds 32 values (lane = element) and stores them as int8 with the scale and the half sums, exactly as
// k_quantize_x_q8 does; xq points at the 32 values, meta at the slot of the group
__device__ inline void ik_quant_warp(float v, int8_t* xq, kern::Q8Meta* meta) {
    const int lane = threadIdx.x & 31;
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = __fdiv_rn(amax, 127.0f);
    const int32_t q = (d > 0.0f) ? max(-127, min(127, __float2int_rn(__fdiv_rn(v, d)))) : 0;
    xq[lane] = static_cast<int8_t>(q);
    int32_t hsum = q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, off);
    const int32_t s0 = __shfl_sync(0xFFFFFFFFu, hsum, 0);
    const int32_t s1 = __shfl_sync(0xFFFFFFFFu, hsum, 16);
    if (lane == 0) *meta = {d, static_cast<int16_t>(s0), static_cast<int16_t>(s1)};
}

}  // namespace tona::cuda
