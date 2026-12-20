// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The fast path's linear layer: quantized weights as stored (Q8_0 through integer SIMD dot products, F16 and F32
// through the shared cpu/ops GEMMs), activations FP32 (quantized per row to Q8_0 for Q8_0 weights).
#pragma once

#include "models/mineru/oracle_ops.h"

namespace tona::mineru::fast {

// Same contract as ref::linear
void linear(const float* x, int64_t m, const TensorInfo& w, const TensorInfo* bias, float* out, int threads);

inline ref::Kernels kernels() { return {fast::linear, true}; }

}  // namespace tona::mineru::fast
