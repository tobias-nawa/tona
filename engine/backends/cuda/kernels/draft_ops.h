// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// DFlash drafter backbone argument types and host launch declarations (kernels/tu/draft_ops.cu).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tona::cuda::kern {

struct DrStep {
    int32_t pos;  // position after the last committed token (first position of the block)
    int32_t pad;
};

struct DrNormArgs {
    const float *x, *w;
    float* y;
    float* ring;  // optional: row (pos - m + b) % ring_rows also gets the output
    const DrStep* step;
    int n, m, ring_rows;
    float eps, in_scale;
};

struct DrConvArgs {
    const float *in, *dyn, *base;
    float* out;
    int d, group, nb, side;
    bool accum;
    float in_scale;
};

struct DrQkArgs {
    float* q;  // [nb][nh][128] in place; nullptr when injecting context
    const float *q_norm, *k, *v, *k_norm;
    __half *Kc, *Vc;
    const DrStep* step;
    int nb, nh, nkv, ring, commit;  // commit > 0: context rows at pos - commit + b, else block rows at pos + b
    float eps, rope_base, q_scale, k_scale, v_scale;
};

struct DrAttnArgs {
    const float* q;
    const __half *Kc, *Vc;
    const float* sinks;  // [nh] or nullptr
    float* out;          // [nb][nh * 128]
    const DrStep* step;
    int nb, nh, nkv, swa, ring;
    float scale;
};

struct DrSwigluArgs {
    const float *g, *u;
    float* out;
    int n;
    float g_scale, u_scale;
};

// Feature tap: rows t >= first of R [nt][d] go to feat[row0 + t - first][tap * d ...] (row stride ntaps * d)
struct FeatTapArgs {
    const float* R;
    float* feat;
    int nt, d, tap, ntaps, first;
    int64_t row0;
};

void launch_dr_set_step(DrStep* step, int32_t pos, cudaStream_t st);
void launch_dr_norm(const DrNormArgs& a, int rows, cudaStream_t st);
void launch_dr_conv(const DrConvArgs& a, cudaStream_t st);
void launch_dr_qk(const DrQkArgs& a, cudaStream_t st);
void launch_dr_attn(const DrAttnArgs& a, cudaStream_t st);
void launch_dr_swiglu(const DrSwigluArgs& a, cudaStream_t st);
void launch_dr_anchor(const float* ring, const DrStep* step, int rows, int d, float* out, cudaStream_t st);
void launch_feat_tap(const FeatTapArgs& a, cudaStream_t st);

}  // namespace tona::cuda::kern
