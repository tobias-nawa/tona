// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The tile kernels of gemm_f16.cpp in two translation units: the scalar ones (gemm_f16.cpp, built for the baseline CPU)
// and the AVX2+FMA+F16C ones (gemm_f16_avx2.cpp, built with /arch:AVX2 on MSVC and with the project's -march
// elsewhere). gemm_f16.cpp picks once, at the first call, by CPUID (cpu/x86_features.h). A tile is `nr` (at most 4)
// output columns for all m rows, so a GEMM makes about n / 4 indirect calls, one per tile, never one per row.
#pragma once

#include <cstdint>

#include "cpu/ops/gemm_f16.h"

namespace tona::cpu::ops::detail {

inline constexpr int64_t kGemmTileN = 4;

struct GemmTiles {
    void (*f16)(const GemmF16Args& args, int64_t n0, int64_t nr);
    void (*f32)(const GemmF32Args& args, int64_t n0, int64_t nr);
};

// The AVX2 tiles; null when this build cannot contain them (not x86-64, or no AVX2 code generation for the file).
const GemmTiles* gemm_tiles_avx2();

// Called by the tile code when its scratch buffer cannot be allocated. Defined in gemm_f16.cpp so that the AVX2 unit
// needs no throwing code of its own.
[[noreturn]] void gemm_scratch_failed();

// Test hook: true makes every GEMM use the scalar tiles, false returns to the CPU's choice.
void gemm_force_scalar(bool on);

}  // namespace tona::cpu::ops::detail
