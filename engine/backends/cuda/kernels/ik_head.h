// Inkling norms and head (block 5): RMS norm with an optional weight (token embedding, attention and MoE inputs,
// output) and the soft cap of the logits; the output depth mix is k_ik_depth_mix with one query and the LM head is
// launch_matvec (Q5_K) on the int8-quantized normed state over the rows of the real vocabulary. Same sums as the CPU
// reference (double), fixed order.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/ik_common.h"

namespace tona::cuda {

// x [n_tok][d] -> out [n_tok][d]; weight null: none. grid n_tok, 256 threads. out may equal x.
__device__ inline void ik_rmsnorm_row(const float* x, const float* weight, float* out, int d, float eps) {
    __shared__ double red[8];
    const float* xr = x + (int64_t)blockIdx.x * d;
    // float over a thread's few values, double across the block: the double units are scarce
    const float part = ik_sumsq<9>(xr, d, threadIdx.x, blockDim.x);
    const double ss = ik_block_sum((double)part, red);
    const float scale = 1.0f / sqrtf((float)(ss / d) + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x)
        out[(int64_t)blockIdx.x * d + i] = xr[i] * scale * (weight ? weight[i] : 1.0f);
}

static __global__ void k_ik_rmsnorm(const float* x, const float* weight, float* out, int d, float eps) {
    ik_rmsnorm_row(x, weight, out, d, eps);
}

// Three vectors (the q, k and v inputs of a visit) in one launch, each in place with its own weight. grid (n_tok, 3)
struct IkNorm3Args {
    float* x[3];
    const float* weight[3];
    int d;
    float eps;
};
static __global__ void k_ik_rmsnorm3(IkNorm3Args a) {
    ik_rmsnorm_row(a.x[blockIdx.y], a.weight[blockIdx.y], a.x[blockIdx.y], a.d, a.eps);
}

// logits [n_tok][width]: the first real columns get cap tanh(x / cap), the padding columns -inf. raw [n_tok][real]
// holds the matvec output when given (the matvec writes rows of `real`), else the values are in logits already
static __global__ void k_ik_softcap(float* logits, const float* raw, int width, int real, float cap, int n_tok) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)n_tok * width) return;
    const int row = (int)(i / width), col = (int)(i % width);
    const float x = raw ? (col < real ? raw[(int64_t)row * real + col] : 0.0f) : logits[i];
    logits[i] = col >= real ? -INFINITY : (cap != 0.0f ? cap * tanhf(x / cap) : x);
}

struct IkNormArgs {
    const float* x;
    const float* weight;  // null: none
    float* out;
    int d, n_tok;
    float eps;
};

inline void launch_ik_rmsnorm(const IkNormArgs& a, cudaStream_t s) {
    k_ik_rmsnorm<<<a.n_tok, 256, 0, s>>>(a.x, a.weight, a.out, a.d, a.eps);
}

inline void launch_ik_rmsnorm3(const IkNorm3Args& a, int n_tok, cudaStream_t s) {
    k_ik_rmsnorm3<<<dim3(n_tok, 3), 256, 0, s>>>(a);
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
