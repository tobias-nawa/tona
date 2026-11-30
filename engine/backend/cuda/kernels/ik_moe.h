// Inkling MoE (block 4) around the quantized expert matvecs: the sigmoid router with a choice bias and eps 1e-20, the
// SITU activation of the fused gate+up output, and the weighted sum of the expert outputs in routing order. The expert
// matvecs themselves are launch_matvec (kernels/matvec.h) on the stacked tensors; x is quantized to int8 per 32 values
// first (launch_quantize_q8). Sums are in a fixed order: a token never depends on the others of the call.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace tona::cuda {

constexpr int kIkMaxExperts = 128;
constexpr int kIkMaxUsed = 8;

struct IkRouteArgs {
    const float* x;       // [n_tok][d] the normed MoE input
    const float* router;  // [n_expert][d] F32
    const float* bias;    // [n_expert], for the choice only
    int* experts;         // [n_tok][n_used]
    float* weights;       // [n_tok][n_used]
    int d, n_expert, n_used, n_tok;
    float eps, scale;
};

// grid n_tok, n_expert threads (one logit each); thread 0 selects the n_used best of score + bias (ties to the lower
// index, as the reference) and normalizes the scores of the chosen
static __global__ void k_ik_route(IkRouteArgs a) {
    __shared__ float score[kIkMaxExperts], key[kIkMaxExperts];
    const int t = blockIdx.x, e = threadIdx.x;
    if (e < a.n_expert) {
        double acc = 0;
        for (int i = 0; i < a.d; ++i) acc += (double)a.router[(int64_t)e * a.d + i] * a.x[(int64_t)t * a.d + i];
        const float s = 1.0f / (1.0f + expf(-(float)acc));
        score[e] = s;
        key[e] = s + a.bias[e];
    }
    __syncthreads();
    if (e != 0) return;
    bool taken[kIkMaxExperts] = {};
    int chosen[kIkMaxUsed];
    float sum = 0.0f;
    for (int u = 0; u < a.n_used; ++u) {
        int best = -1;
        for (int j = 0; j < a.n_expert; ++j)
            if (!taken[j] && (best < 0 || key[j] > key[best])) best = j;
        taken[best] = true;
        chosen[u] = best;
        sum += score[best];
    }
    for (int u = 0; u < a.n_used; ++u) {
        a.experts[(int64_t)t * a.n_used + u] = chosen[u];
        a.weights[(int64_t)t * a.n_used + u] = score[chosen[u]] / (sum + a.eps) * a.scale;
    }
}

inline void launch_ik_route(const IkRouteArgs& a, cudaStream_t s) { k_ik_route<<<a.n_tok, kIkMaxExperts, 0, s>>>(a); }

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
