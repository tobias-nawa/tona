// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling norms and head (block 5): RMS norm with an optional weight (token embedding, attention and MoE inputs,
// output) and the soft cap of the logits; the output depth mix is k_ik_depth_mix with one query and the LM head is
// launch_matvec (Q5_K) on the int8-quantized normed state over the rows of the real vocabulary. Same sums as the CPU
// reference (double), fixed order.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/inkling/ik_common.h"

namespace tona::cuda {

struct IkNormArgs {
    const float* x;
    const float* weight;  // null: none
    float* out;
    int d, n_tok;
    float eps;
    int8_t* xq = nullptr;
    kern::Q8Meta* meta = nullptr;
    __half* xh = nullptr;
};

// x [n_tok][d] -> out [n_tok][d]; weight null: none. grid n_tok, 256 threads. out may equal x.
// Optional fused quantize: when xh is set, writes F16 [n_tok][d]; else when xq is set (d % 32 == 0), writes Q8 + meta.
__device__ inline void ik_rmsnorm_row(const IkNormArgs& a) {
    __shared__ double red[8];
    const int64_t row = (int64_t)blockIdx.x * a.d;
    const float* xr = a.x + row;
    // float over a thread's few values, double across the block: the double units are scarce
    const float part = ik_sumsq<9>(xr, a.d, threadIdx.x, blockDim.x);
    const double ss = ik_block_sum((double)part, red);
    const float scale = 1.0f / sqrtf((float)(ss / a.d) + a.eps);
    for (int i = threadIdx.x; i < a.d; i += blockDim.x) {
        const float v = xr[i] * scale * (a.weight ? a.weight[i] : 1.0f);
        a.out[row + i] = v;
        if (a.xh)
            a.xh[row + i] = __float2half(v);
        else if (a.xq)
            ik_quant_warp(v, a.xq + row + (i & ~31), a.meta + (row + i) / 32);
    }
}

static __global__ void k_ik_rmsnorm(IkNormArgs a) { ik_rmsnorm_row(a); }

// Three vectors (the q, k and v inputs of a visit) in one launch, each in place with its own weight. grid (n_tok, 3)
struct IkNorm3Args {
    float* x[3];
    const float* weight[3];
    int d;
    float eps;
    int8_t* xq = nullptr;          // contiguous [3][n_tok][d] when set
    kern::Q8Meta* meta = nullptr;  // contiguous [3][n_tok][d / 32] when set
    __half* xh = nullptr;          // contiguous [3][n_tok][d] when set
    int n_tok = 0;
};
static __global__ void k_ik_rmsnorm3(IkNorm3Args a) {
    const int64_t off = (int64_t)blockIdx.y * a.n_tok * a.d;
    IkNormArgs r{a.x[blockIdx.y],
                 a.weight[blockIdx.y],
                 a.x[blockIdx.y],
                 a.d,
                 a.n_tok,
                 a.eps,
                 a.xq ? a.xq + off : nullptr,
                 a.meta ? a.meta + off / 32 : nullptr,
                 a.xh ? a.xh + off : nullptr};
    ik_rmsnorm_row(r);
}

// logits [n_tok][width]: the first real columns get cap tanh(x / cap), the padding columns -inf. raw [n_tok][real]
// holds the matvec output when given (the matvec writes rows of `real`), else the values are in logits already
static __global__ void k_ik_softcap(float* logits, const float* raw, int width, int real, float cap, int n_tok) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)n_tok * width) return;
    const int row = (int)(i / width), col = (int)(i % width);
    if (col >= real) {
        logits[i] = -INFINITY;
        return;
    }
    const float x = raw ? raw[(int64_t)row * real + col] : logits[i];
    logits[i] = cap != 0.0f ? cap * tanhf(x / cap) : x;
}

inline void launch_ik_rmsnorm(const IkNormArgs& a, cudaStream_t s) { k_ik_rmsnorm<<<a.n_tok, 256, 0, s>>>(a); }

inline void launch_ik_rmsnorm3(const IkNorm3Args& a, int n_tok, cudaStream_t s) {
    IkNorm3Args args = a;
    args.n_tok = n_tok;
    k_ik_rmsnorm3<<<dim3(n_tok, 3), 256, 0, s>>>(args);
}

// x[i] += y[i]
static __global__ void k_ik_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] + y[i];
}

// out[i] = a[i] + b[i]
static __global__ void k_ik_add3(const float* a, const float* b, float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

}  // namespace tona::cuda
