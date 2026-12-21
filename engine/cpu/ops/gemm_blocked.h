// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Blocked AVX-512 GEMM for many rows (the vision encoder of MinerU). Same arguments as gemm_f16 and gemm_f32.
#pragma once

#include "cpu/ops/gemm_f16.h"

namespace tona::cpu::ops {

// Same result per output as gemm_f16 / gemm_f32 up to the rounding of the k tail; falls back to them when the CPU has
// no AVX-512 or the call has fewer than 12 rows. The legacy kernels stay the only ones that other callers reach.
void gemm_f16_blocked(const GemmF16Args& args);
void gemm_f32_blocked(const GemmF32Args& args);

}  // namespace tona::cpu::ops
