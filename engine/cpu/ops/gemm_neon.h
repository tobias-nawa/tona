// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// F32 and F16 GEMM for arm64 (NEON), the blocked counterpart of the AVX2 kernels in gemm_f16.cpp and the AVX-512 kernel
// in gemm_dot_avx512.cpp. Every output has the summation order of those kernels: eight partial sums over k in steps of
// 8 (lane j takes the elements i = j mod 8, one fused multiply-add per step), the fixed horizontal sum (lane l plus
// lane l + 4, then plus the upper pair, then the two halves), the k % 8 tail one product at a time without fusing, then
// the bias. A k that is a multiple of 8 gives the bits of the x86 kernels; only the order of the loops around the sums
// differs, so the converted weights and the rows of A are reused from cache.
#pragma once

#include "cpu/ops/gemm_f16.h"

namespace tona::cpu::ops::detail {

// arm64 builds only (gemm_neon.cpp is not compiled elsewhere); the argument checks are those of gemm_f16 / gemm_f32
void gemm_neon_f16(const GemmF16Args& args);
void gemm_neon_f32(const GemmF32Args& args);

}  // namespace tona::cpu::ops::detail
