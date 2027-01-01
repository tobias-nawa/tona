// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling MoE (block 4) around the quantized expert matvecs: the sigmoid router with a choice bias and eps 1e-20, the
// SITU activation of the fused gate+up output, and the weighted sum of the expert outputs in routing order. The expert
// matvecs themselves are launch_matvec (kernels/matvec.h) on the stacked tensors; x is quantized to int8 per 32 values
// first (launch_quantize_q8). Sums are in a fixed order: a token never depends on the others of the call.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/inkling/ik_common.h"
#include "backends/cuda/kernels/inkling/ik_rowgemm.h"

namespace tona::cuda {

constexpr int kIkMaxExperts = 128;
constexpr int kIkMaxUsed = 8;

struct IkRouteArgs {
    const float* x;       // [n_tok][d] the normed MoE input
    const float* router;  // [n_expert][d] F32 (null when router_bf16 is set)
    const float* bias;    // [n_expert], for the choice only
    int* experts;         // [n_tok][n_used]
    float* weights;       // [n_tok][n_used]
    int d, n_expert, n_used, n_tok;
    float eps, scale;
    const __nv_bfloat16* router_bf16 = nullptr;  // exact BF16 storage when set (half the bytes, bit-identical)
};

// grid (n_expert, n_tok), 128 threads: the logit of one expert as a double sum (the double units of one SM are few, so
// the experts spread over all SMs), then sigmoid and the choice key
template <bool Bf16>
static __global__ void k_ik_route_logit(IkRouteArgs a, float* score, float* key) {
    __shared__ double red[4];
    const int e = blockIdx.x, t = blockIdx.y;
    const float* x = a.x + (int64_t)t * a.d;
    float part = 0.0f;  // float over a thread's few values, double across the block
    const int64_t row_off = (int64_t)e * a.d;
    for (int i0 = threadIdx.x; i0 < a.d; i0 += (int)blockDim.x * 9) {  // 9 loads of each in flight
        float wv[9], xv[9];
#pragma unroll
        for (int u = 0; u < 9; ++u) {
            const int i = i0 + u * (int)blockDim.x;
            if constexpr (Bf16)
                wv[u] = i < a.d ? __bfloat162float(a.router_bf16[row_off + i]) : 0.0f;
            else
                wv[u] = i < a.d ? a.router[row_off + i] : 0.0f;
            xv[u] = i < a.d ? x[i] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < 9; ++u)
            if (i0 + u * (int)blockDim.x < a.d) part += wv[u] * xv[u];
    }
    double acc = part;
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x != 0) return;
    const float s = 1.0f / (1.0f + expf(-(float)(red[0] + red[1] + red[2] + red[3])));
    score[(int64_t)t * a.n_expert + e] = s;
    key[(int64_t)t * a.n_expert + e] = s + a.bias[e];
}

// grid n_tok, one warp: picks the n_used best keys (ties to the lower index, as the reference) and normalizes the
// scores of the chosen
constexpr int kIkKeysPerLane = kIkMaxExperts / 32;  // the keys and the taken flags of a lane stay in registers

// The best key not taken yet over the lane's keys, then over the warp (ties to the lower index, as the reference)
__device__ inline int ik_best_key(const float (&kv)[kIkKeysPerLane], const bool (&taken)[kIkKeysPerLane],
                                  int n_expert) {
    const int lane = threadIdx.x;
    float bk = -INFINITY;
    int bi = 0x7fffffff;
#pragma unroll
    for (int q = 0; q < kIkKeysPerLane; ++q) {
        const int e = lane + 32 * q;
        if (e < n_expert && !taken[q] && kv[q] > bk) bk = kv[q], bi = e;  // ascending e: the first of equal keys stays
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ok = __shfl_xor_sync(0xffffffffu, bk, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ok > bk || (ok == bk && oi < bi)) bk = ok, bi = oi;
    }
    return bi == 0x7fffffff ? 0 : bi;  // no key above -inf (a NaN input): stay inside the tensor
}

static __global__ void k_ik_route_pick(IkRouteArgs a, const float* score_all, const float* key_all) {
    const int t = blockIdx.x, lane = threadIdx.x;
    const float* score = score_all + (int64_t)t * a.n_expert;
    const float* key = key_all + (int64_t)t * a.n_expert;
    float kv[kIkKeysPerLane];
    bool taken[kIkKeysPerLane];
#pragma unroll
    for (int q = 0; q < kIkKeysPerLane; ++q) {
        kv[q] = lane + 32 * q < a.n_expert ? key[lane + 32 * q] : 0.0f;
        taken[q] = false;
    }
    float sum = 0.0f;
    int chosen[kIkMaxUsed] = {};
    for (int u = 0; u < a.n_used; ++u) {
        const int bi = ik_best_key(kv, taken, a.n_expert);
        chosen[u] = bi;
        sum += score[bi];
#pragma unroll
        for (int q = 0; q < kIkKeysPerLane; ++q)
            if (bi == lane + 32 * q) taken[q] = true;
    }
    if (lane < a.n_used) {
        int e = chosen[0];
        for (int u = 1; u < kIkMaxUsed; ++u)
            if (u == lane) e = chosen[u];
        a.experts[(int64_t)t * a.n_used + lane] = e;
        a.weights[(int64_t)t * a.n_used + lane] = score[e] / (sum + a.eps) * a.scale;
    }
}

// Wide passes: the logits of all tokens by the row GEMM (kernels/ik_rowgemm.h, float sums: the narrow kernel's double
// sum is slow on the double units of this GPU), then sigmoid and key. Differs from the narrow kernel in the last bits
// of a logit, which matters only for a near tie of two experts.
static __global__ void k_ik_route_score(IkRouteArgs a, float* score, float* key) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)a.n_tok * a.n_expert) return;
    const float s = 1.0f / (1.0f + expf(-score[i]));
    score[i] = s;
    key[i] = s + a.bias[i % a.n_expert];
}

// score and key: [n_tok][n_expert] scratch
inline void launch_ik_route(const IkRouteArgs& a, float* score, float* key, float* part, cudaStream_t s,
                            bool force_wide = false) {
    if ((force_wide || a.n_tok > 8) && ik_rowgemm_supported(a.d)) {
        if (a.router_bf16)
            launch_ik_rowgemm<true>(a.router_bf16, a.x, score, {a.d, a.n_expert, a.n_tok, part}, s);
        else
            launch_ik_rowgemm<false>(a.router, a.x, score, {a.d, a.n_expert, a.n_tok, part}, s);
        k_ik_route_score<<<(a.n_tok * a.n_expert + 255) / 256, 256, 0, s>>>(a, score, key);
    } else if (a.router_bf16) {
        k_ik_route_logit<true><<<dim3(a.n_expert, a.n_tok), 128, 0, s>>>(a, score, key);
    } else {
        k_ik_route_logit<false><<<dim3(a.n_expert, a.n_tok), 128, 0, s>>>(a, score, key);
    }
    k_ik_route_pick<<<a.n_tok, 32, 0, s>>>(a, score, key);
}

// beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb); gu: [n_work][2 ff] (gate rows first), act: [n_work][ff]
static __global__ void k_ik_situ(const float* gu, float* act, int ff, int64_t n_work, float beta, float lb) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_work * ff) return;
    const int64_t w = i / ff;
    const int j = (int)(i % ff);
    const float g = gu[w * 2 * ff + j], u = gu[w * 2 * ff + ff + j];
    const float a = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g)));
    act[i] = a * (lb > 0.0f ? lb * tanhf(u / lb) : u);
}

struct IkSituArgs {
    const float* gu;     // [n_work][2 ff] gate rows first
    int8_t* xq;          // [n_work][ff]
    kern::Q8Meta* meta;  // [n_work][ff / 32]
    int ff;              // a multiple of 32
    int64_t n_work;
    float beta, lb;
    __half* xh = nullptr;  // when set: the result as F16 [n_work][ff] instead of int8 and scales
};

// SITU of the fused gate+up output and the int8 quantization of the result per 32 values, one warp per group
static __global__ void k_ik_situ_quant(IkSituArgs a) {
    const int64_t group = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (group >= a.n_work * (a.ff / 32)) return;
    const int lane = threadIdx.x & 31;
    const int64_t i = group * 32 + lane, w = i / a.ff;
    const int j = (int)(i % a.ff);
    const float g = a.gu[w * 2 * a.ff + j], u = a.gu[w * 2 * a.ff + a.ff + j];
    const float s = a.beta * tanhf(g / a.beta) * (1.0f / (1.0f + expf(-g)));
    const float r = s * (a.lb > 0.0f ? a.lb * tanhf(u / a.lb) : u);
    if (a.xh)
        a.xh[i] = __float2half(r);
    else
        ik_quant_warp(r, a.xq + group * 32, a.meta + group);
}

// out[t][j] = sum over the n_used experts, in routing order, of weight * y[t * n_used + i][j]
static __global__ void k_ik_moe_combine(const float* y, const float* weights, float* out, int d, int n_used,
                                        int n_tok) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)n_tok * d) return;
    const int64_t t = i / d;
    const int j = (int)(i % d);
    float acc = 0.0f;
    for (int u = 0; u < n_used; ++u)
        acc = __fadd_rn(acc, __fmul_rn(weights[t * n_used + u], y[(t * n_used + u) * d + j]));
    out[i] = acc;
}

}  // namespace tona::cuda
