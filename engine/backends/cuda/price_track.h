// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The price tracker is shared code (core/experts/price_track.h); the CUDA engine uses it under its own namespace. It
// never lets the scale fall below 1 (see the header); the HIP planner uses CpuCost (core/experts/cpu_cost.h), which
// may.
#pragma once
#include "core/experts/price_track.h"

namespace tona::cuda {
using backend::PriceTracker;
}  // namespace tona::cuda
