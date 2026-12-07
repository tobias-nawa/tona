// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Block reductions for the kernels of runtime/inkling (wave32; blockDim.x a multiple of 32, at most 1024). Every thread
// of the block must call them.
#pragma once

#include <hip/hip_runtime.h>

#include "backends/hip/kernels/matvec/matvec.h"

namespace tona::gpu::inkling {

constexpr int kWave = 32;

__device__ inline float block_sum(float v) {
    __shared__ float part[32];
    for (int off = kWave / 2; off > 0; off /= 2) v += __shfl_xor(v, off, kWave);
    const int w = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    __syncthreads();
    if (lane == 0) part[w] = v;
    __syncthreads();
    float t = 0;
    for (int i = 0; i < (int)(blockDim.x / kWave); i++) t += part[i];
    return t;
}

__device__ inline float block_max(float v) {
    __shared__ float part[32];
    for (int off = kWave / 2; off > 0; off /= 2) v = fmaxf(v, __shfl_xor(v, off, kWave));
    const int w = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    __syncthreads();
    if (lane == 0) part[w] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < (int)(blockDim.x / kWave); i++) t = fmaxf(t, part[i]);
    return t;
}

__device__ inline void block_max3(float (&v)[3]) {
    __shared__ float part[3][32];
    const int w = threadIdx.x / kWave, lane = threadIdx.x % kWave, nw = blockDim.x / kWave;
#pragma unroll
    for (int g = 0; g < 3; g++) {
        for (int off = kWave / 2; off > 0; off /= 2) v[g] = fmaxf(v[g], __shfl_xor(v[g], off, kWave));
        if (lane == 0) part[g][w] = v[g];
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < 3; g++) {
        float t = -INFINITY;
        for (int i = 0; i < nw; i++) t = fmaxf(t, part[g][i]);
        v[g] = t;
    }
}

__device__ inline void block_sum3(float (&v)[3]) {
    __shared__ float part[3][32];
    const int w = threadIdx.x / kWave, lane = threadIdx.x % kWave, nw = blockDim.x / kWave;
#pragma unroll
    for (int g = 0; g < 3; g++) {
        for (int off = kWave / 2; off > 0; off /= 2) v[g] += __shfl_xor(v[g], off, kWave);
        if (lane == 0) part[g][w] = v[g];
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < 3; g++) {
        float t = 0.0f;
        for (int i = 0; i < nw; i++) t += part[g][i];
        v[g] = t;
    }
}

__device__ inline float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

// One wave per block of 32 contiguous elements: matches k_quantize_q8 bit-for-bit.
__device__ inline void quantize_q8_warp(float v, int64_t i, int64_t n, int8_t* q, tona::gpu::Q8Meta* meta) {
    const int lane = threadIdx.x % kWave;
    float amax = fabsf(v);
    for (int off = kWave / 2; off > 0; off /= 2) amax = fmaxf(amax, __shfl_xor(amax, off, kWave));
    const float d = amax / 127.0f;
    const int qi = d > 0 ? (int)rintf(v / d) : 0;
    int s = qi;
    for (int off = 8; off > 0; off /= 2) s += __shfl_xor(s, off, kWave);
    if (i < n) q[i] = (int8_t)qi;
    if (i < n && lane == 0) meta[i / 32].d = d, meta[i / 32].s0 = (int16_t)s;
    if (i < n && lane == 16) meta[i / 32].s1 = (int16_t)s;
}

}  // namespace tona::gpu::inkling
