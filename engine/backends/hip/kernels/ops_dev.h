// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared device helpers for kernels/ops.hip and kernels/ops_recur.hip.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>

namespace tona::gpu::ops {
namespace {

constexpr int WAVE = 32;

[[maybe_unused]] __device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
[[maybe_unused]] __device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }

// Sum over a block (blockDim.x a multiple of 32, at most 1024)
[[maybe_unused]] __device__ float block_sum(float v) {
    __shared__ float part[32];
    for (int off = WAVE / 2; off > 0; off /= 2) v += __shfl_xor(v, off, WAVE);
    const int w = threadIdx.x / WAVE, lane = threadIdx.x % WAVE;
    __syncthreads();
    if (lane == 0) part[w] = v;
    __syncthreads();
    float t = 0;
    for (int i = 0; i < (int)(blockDim.x / WAVE); i++) t += part[i];
    return t;
}

[[maybe_unused]] __device__ float block_max(float v) {
    __shared__ float part[32];
    for (int off = WAVE / 2; off > 0; off /= 2) v = fmaxf(v, __shfl_xor(v, off, WAVE));
    const int w = threadIdx.x / WAVE, lane = threadIdx.x % WAVE;
    __syncthreads();
    if (lane == 0) part[w] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < (int)(blockDim.x / WAVE); i++) t = fmaxf(t, part[i]);
    return t;
}

[[maybe_unused]] int blocks(int n, int t = 256) { return (n + t - 1) / t; }

}  // namespace
}  // namespace tona::gpu::ops
