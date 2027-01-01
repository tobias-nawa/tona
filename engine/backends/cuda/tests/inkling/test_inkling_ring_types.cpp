// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The expert tensors of the Inkling GGUF files (gate/up: IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S; down: IQ4_NL,
// Q2_0) all take the grouped GEMM in a wide pass, so the host-expert ring covers every one of them.
#include <cstdint>
#include <cstdio>
#include <initializer_list>

#include "backends/cuda/kernels/inkling/ik_gemm_check.h"

int main() {
    const int d = 2304, ff = 1152;  // Inkling-2-Mini
    int fails = 0;
    for (const uint32_t type : {16u, 17u, 18u, 19u, 20u, 21u, 22u, 42u}) {
        fails += !tona::cuda::ik_experts_use_gemm(type, d, 2 * ff);  // gate/up
        fails += !tona::cuda::ik_experts_use_gemm(type, ff, d);      // down
    }
    fails += tona::cuda::ik_experts_use_gemm(0, d, 2 * ff);       // F32 experts read through the matvec
    fails += tona::cuda::ik_experts_use_gemm(21, d + 1, 2 * ff);  // k that is no multiple of 64: the matvec
    std::printf(fails ? "test_inkling_ring_types: %d FAILED\n" : "test_inkling_ring_types: ok\n", fails);
    return fails ? 1 : 0;
}
