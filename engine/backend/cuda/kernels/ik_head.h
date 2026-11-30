// Inkling norms and head (block 5): RMS norm with an optional weight (token embedding, attention and MoE inputs,
// output) and the soft cap of the logits; the output depth mix is k_ik_depth_mix with one query and the LM head is
// launch_matvec (Q5_K) on the int8-quantized normed state over the rows of the real vocabulary. Same sums as the CPU
// reference (double), fixed order.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "backend/cuda/kernels/ik_common.h"

namespace tona::cuda {

// x [n_tok][d] -> out [n_tok][d]; weight null: none. grid n_tok, 256 threads. out may equal x.
static __global__ void k_ik_rmsnorm(const float* x, const float* weight, float* out, int d, float eps) {
    __shared__ double red[8];
    const float* xr = x + (int64_t)blockIdx.x * d;
    double ss = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) ss += (double)xr[i] * xr[i];
    ss = ik_block_sum(ss, red);
    const float scale = 1.0f / sqrtf((float)(ss / d) + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x)
        out[(int64_t)blockIdx.x * d + i] = xr[i] * scale * (weight ? weight[i] : 1.0f);
}

// logits [n_tok][width]: the first real columns get cap tanh(x / cap), the padding columns -inf
static __global__ void k_ik_softcap(float* logits, int width, int real, float cap, int n_tok) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)n_tok * width) return;
    const int col = (int)(i % width);
    logits[i] = col >= real ? -INFINITY : (cap != 0.0f ? cap * tanhf(logits[i] / cap) : logits[i]);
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

// x[i] += y[i]
static __global__ void k_ik_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] + y[i];
}

// The K and V rows of one token into the F16 cache at slot `slot` of rows of n values
static __global__ void k_ik_kv_store(const float* k, const float* v, uint16_t* kc, uint16_t* vc, int64_t slot, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    reinterpret_cast<__half*>(kc)[slot * n + i] = __float2half(k[i]);
    reinterpret_cast<__half*>(vc)[slot * n + i] = __float2half(v[i]);
}

}  // namespace tona::cuda
