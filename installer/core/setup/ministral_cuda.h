// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The context the CUDA engine gives Ministral 3: what the card holds after the context, the reserve, the weights and
// the work buffers of the pass, divided by the planner's bytes per position (backends/cuda/models/ministral3/
// backend.cu fit_context).
#pragma once

#include <cstdint>

#include "core/flow.h"
#include "core/setup/kv_plan.h"

namespace tona::install {

// `card`: the free memory of the idle card in bytes (before the engine's context)
int64_t ministral_cuda_ctx(const Settings& s, int64_t card, int64_t wanted);

}  // namespace tona::install
