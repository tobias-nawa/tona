// Block reductions for the kernels of runtime/inkling (wave32; blockDim.x a multiple of 32, at most 1024). Every thread
// of the block must call them.
#pragma once

#include <hip/hip_runtime.h>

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

__device__ inline float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

}  // namespace tona::gpu::inkling
