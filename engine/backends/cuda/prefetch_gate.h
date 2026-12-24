// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The prefetch rule is shared code (core/experts/prefetch_gate.h); the CUDA engine uses it under its own namespace.
// Its two ratios are CUDA measurements (RTX 4090 and RTX 5060 Ti, see the header); the HIP engine caps the prefetch at
// a fixed count per layer instead (research/measurements, lever audit 1.1) and does not use the rule.
#pragma once
#include "core/experts/prefetch_gate.h"

namespace tona::cuda {
using backend::PrefetchGate;
using backend::steady_ms;
}  // namespace tona::cuda
