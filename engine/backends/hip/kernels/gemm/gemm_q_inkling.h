// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GEMM with IQ2_XS and IQ1_S weights, the part of gemm_q (gpu/gemm.h) that lives in its own unit
// (gemm_q_inkling.hip). IQ2_XXS of the same model stays in the Bolt unit (gemm_q_bolt.h).
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "backends/hip/kernels/gemm/gemm.h"

namespace tona::gpu {

bool gemm_q_inkling_type(uint32_t type);
void gemm_q_inkling(uint32_t type, const GemmQSeg* segs, int nseg, hipStream_t stream);
// dequant_f16_multi and dequant_fp8 (gpu/gemm.h) for these types (gemm_dequant_inkling.hip)
void dequant_inkling_multi(const DequantShape& d, const void* const* w, _Float16* const* out, int n,
                           hipStream_t stream);
void dequant_inkling_fp8(const DequantShape& d, const void* w, uint8_t* out, float* scale, hipStream_t stream);

}  // namespace tona::gpu
