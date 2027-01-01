// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// 1-launch Grouped Tensor-Core MoE prefill GEMM types and host launch declarations (kernels/tu/moe_tc_gemm.cu).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tona::cuda::kern {

struct MoeTcTask {
    int32_t slot;
    int32_t offset;
    int32_t m0;
    int32_t cnt;
};

struct MoeTcGateUpArgs {
    const __half* xn_f16;
    const uint8_t* w_gate;
    const uint8_t* w_up;
    const int32_t* all_idx;
    const MoeTcTask* tasks;
    __half* act_f16;
    int64_t row_bytes_g;
    int64_t exp_bytes_g;
    int64_t row_bytes_u;
    int64_t exp_bytes_u;
    int d;
    int eff;
};

struct MoeTcDownArgs {
    const __half* act_f16;
    const uint8_t* w_down;
    const int32_t* all_idx;
    const float* all_w;
    const MoeTcTask* tasks;
    int64_t* moe_acc;
    int64_t row_bytes;
    int64_t exp_bytes;
    int d;
    int eff;
};

bool launch_moe_tc_gate_up(uint32_t tg, uint32_t tu, int n_tasks, const MoeTcGateUpArgs& a, cudaStream_t st);
bool launch_moe_tc_down(uint32_t td, int n_tasks, const MoeTcDownArgs& a, cudaStream_t st);

}  // namespace tona::cuda::kern
