// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling depth attention and loop controller argument types and host launch declarations (kernels/tu/ik_mix.cu).
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/inkling/ik_gemm_check.h"

namespace tona::cuda {

constexpr int kIkMaxStates = 9;
constexpr int kIkMixThreads = 32 * kIkMaxStates;
constexpr int kIkMixNormThreads = 256;  // the thread mapping the norm sums were defined with
constexpr int kIkMixPer = 72;           // values per lane held in registers (d up to 32 x 72)
constexpr int kIkMaxCtl = 3;

struct IkMixArgs {
    const float* states;   // [n_tok][n_states][d]: the newest block state first, the current input last
    const float* queries;  // [n_queries][d]
    float* out;            // [n_queries][n_tok][d]
    int d, n_states, n_queries, n_tok;
    float eps;
    int tok_off = 0;  // with ptrs: the first token of the call inside the state vectors
    // Fused RMS norm of every output (norm_eps > 0): weights per query, null for none
    float norm_eps = 0.0f;
    const float* norm_w[3] = {};
    // Optional fused quantize of the normed output (when norm_eps > 0): [n_queries][n_tok][d]
    int8_t* qx_xq = nullptr;
    kern::Q8Meta* qx_meta = nullptr;
    __half* qx_xh = nullptr;
    // When ptrs[0] is set, the states are these device vectors [token][d] (same order) instead of `states`
    const float* ptrs[kIkMaxStates];
};

struct IkCtlArgs {
    const float *cur, *msg;             // [n_tok][d]
    const float *down, *gain, *forget;  // F32 weights: down [rank][2d], gain and forget [d][rank]
    float* scratch_gate;                // [n_tok][rank]
    float* out;                         // [n_tok][d]
    int d, rank, n_tok;
    float* xn = nullptr;    // wide passes: scratch [n_tok][2 d]
    float* part = nullptr;  // wide passes: partial sums of the row GEMM (IkRowShape::part)
    // Exact BF16 storage when set (half the bytes, bit-identical to F32)
    const __nv_bfloat16 *down_bf16 = nullptr, *gain_bf16 = nullptr, *forget_bf16 = nullptr;
};

struct IkCtlBatch {
    IkCtlArgs item[kIkMaxCtl];
    int n;
};

inline bool ik_ctl_bf16(const IkCtlArgs& a) { return a.down_bf16 && a.gain_bf16 && a.forget_bf16; }

inline bool ik_ctl_wide(const IkCtlArgs& a) { return a.xn && ik_ctl_wide_shape_ok(a.d, a.rank); }

void launch_ik_depth_mix(const IkMixArgs& a, cudaStream_t s);
void launch_ik_depth_mix_pair(const IkMixArgs& first, const IkMixArgs& second, cudaStream_t s);
void launch_ik_controller_wide(const IkCtlArgs& a, cudaStream_t s);
void launch_ik_controllers(const IkCtlBatch& b, cudaStream_t s);
void launch_ik_controller(const IkCtlArgs& a, cudaStream_t s);

}  // namespace tona::cuda
