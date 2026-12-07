// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One translation unit per epilogue of kernels/ik_expert_gemm.h: the instances of all quant types of one kind build in
// parallel with the others.
#include "backends/cuda/gemm/grouped_experts.h"
#include "backends/cuda/kernels/ik_expert_gemm.h"

namespace tona::cuda {

bool ikx_launch_silu(uint32_t type, int bm, const IkxArgs& a, int n_tasks, cudaStream_t st) {
    return ikx_launch_any<kIkxSiluGateUp, 8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42>(type, bm, a,
                                                                                                     n_tasks, st);
}

}  // namespace tona::cuda
