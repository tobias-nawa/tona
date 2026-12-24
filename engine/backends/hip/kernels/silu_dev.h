// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// SiLU as the prefill and the megakernel compute it. One definition, so that a fused epilogue and the separate SwiGLU
// kernel give the same bits.
#pragma once

#include <hip/hip_runtime.h>

namespace tona::gpu {
namespace {

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }

}  // namespace
}  // namespace tona::gpu
