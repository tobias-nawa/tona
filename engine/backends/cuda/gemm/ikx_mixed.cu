// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Separate gate (silu) and up (multiply into act) grouped expert GEMMs when gate_exps and up_exps differ in quant
// type or layout (e.g. mixed IQ1_S / IQ2_XXS / IQ1_M MoE layers).
#include "backends/cuda/gemm/grouped_experts.h"
#include "backends/cuda/kernels/ik_expert_gemm.h"

namespace tona::cuda {

bool ikx_launch_silu_only(uint32_t type, int bm, const IkxArgs& a, int n_tasks, cudaStream_t st) {
    return ikx_launch_any<kIkxSilu, 8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42>(type, bm, a, n_tasks,
                                                                                               st);
}

bool ikx_launch_mul_act(uint32_t type, int bm, const IkxArgs& a, int n_tasks, cudaStream_t st) {
    return ikx_launch_any<kIkxMulAct, 8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42>(type, bm, a, n_tasks,
                                                                                                 st);
}

}  // namespace tona::cuda
