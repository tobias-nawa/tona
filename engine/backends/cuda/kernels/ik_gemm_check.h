// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host type and shape predicates for CUDA Inkling F16 tensor-core GEMM and expert dispatch (no CUDA headers).
#pragma once

#include <cstdint>

namespace tona::cuda {

constexpr int kIkGemmShapeBk = 64;  // ik_gemm.h kIkGemmBk (64-column K chunks)

// GGML types supported by the fused F16 tensor-core GEMM (types whose decoder yields int8 sub-blocks).
inline bool ik_gemm_supported(uint32_t type) {
    constexpr uint32_t kTypes[] = {8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42};
    for (uint32_t t : kTypes) {
        if (t == type) return true;
    }
    return false;
}

// Fused ik_gemm kernels step K in 64-element chunks (kIkGemmBk) and require even out_rows.
inline bool ik_gemm_shape_ok(int k, int out_rows) {
    return k > 0 && (k % kIkGemmShapeBk) == 0 && out_rows > 0 && (out_rows % 2) == 0;
}

// Float weight types (F32=0, F16=1, BF16=30) read FP32 activations (a.xf); quantized types read Q8 (a.xq / a.meta).
inline bool ik_type_needs_q8(uint32_t type) { return type != 0 && type != 1 && type != 30; }

// Both type and shape must match for ik_gemm_launch; otherwise projections fall back to launch_matvec.
inline bool ik_experts_use_gemm(uint32_t type, int k, int out_rows) {
    return ik_gemm_supported(type) && ik_gemm_shape_ok(k, out_rows);
}

enum class IkExpertActMode {
    Float,  // F32/F16/BF16 down_exps: write FP32 SITU activations to scratch (b.xf)
    Q8,     // quantized down_exps via launch_matvec: quantize SITU activations to Q8 (b.xq / b.meta)
    Half,   // quantized down_exps via wide grouped GEMM: write F16 SITU activations to xh
};

inline IkExpertActMode ik_down_act_mode(bool wide_pass, uint32_t down_type, int ff, int d) {
    if (wide_pass && ik_experts_use_gemm(down_type, ff, d)) return IkExpertActMode::Half;
    if (ik_type_needs_q8(down_type)) return IkExpertActMode::Q8;
    return IkExpertActMode::Float;
}

}  // namespace tona::cuda
