// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// LiLiCorr scorer argument types and host launch declarations (kernels/tu/lc_ops.cu).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace tona::cuda::kern::lc {

struct Linear {
    const void* w = nullptr;
    const float* bias = nullptr;
    int64_t in = 0, out = 0;
    uint32_t type = 0;  // 0: F32, 40: NVFP4
    float scale = 1.0f;
};

struct LinearArgs {
    Linear L;
    const float* x;
    float* y;
    int nb;
    bool silu = false;
    bool add_res = false;
    float* part = nullptr;  // split-K partial sums [splits][nb][out]; nullptr: one block column runs the whole K
    int64_t part_cap = 0;   // floats in part
};

struct CombineArgs {
    float* x;
    const float *pass_states, *feat_out, *slot_emb, *rank_emb;
    int slots, top_k, hidden;
};

struct RmsNormArgs {
    const float *x, *w;
    float* y;
    int rows, cols;
    float eps;
};

struct AttnArgs {
    const float *qkv, *bias;
    float* ctx;
    int nodes, hidden, heads;
};

struct FactorInArgs {
    const float *x_hat, *a_hat;
    float* out;
    int nodes, hidden;
};

struct L2NormArgs {
    float* x;
    int rows, cols;
    float eps;
};

struct CosineArgs {
    const float *anchor_v, *out_v, *in_v;
    float *first_scores, *trans_scores;
    int slots, top_k, factor_dim;
    float logit_scale;
};

void launch_linear(const LinearArgs& a, cudaStream_t st);
void launch_combine(const CombineArgs& a, cudaStream_t st);
void launch_rmsnorm(const RmsNormArgs& a, cudaStream_t st);
void launch_attn(const AttnArgs& a, cudaStream_t st);
void launch_factor_in(const FactorInArgs& a, cudaStream_t st);
void launch_l2norm(const L2NormArgs& a, cudaStream_t st);
void launch_cosine(const CosineArgs& a, cudaStream_t st);

}  // namespace tona::cuda::kern::lc
