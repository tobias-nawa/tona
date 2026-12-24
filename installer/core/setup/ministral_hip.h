// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The context the HIP engine gives Ministral 3: what the card holds after the runtime, the reserve, the weights and the
// work buffers of the prompt pass, divided by the planner's bytes per position (backends/hip/models/ministral3/
// backend.hip fit_context).
#pragma once

#include <cstdint>

#include "core/flow.h"
#include "core/setup/kv_plan.h"

namespace tona::install {

// `card`: the free memory of the idle card in bytes (before the engine's runtime)
int64_t ministral_hip_ctx(const Settings& s, int64_t card, int64_t wanted);

}  // namespace tona::install
