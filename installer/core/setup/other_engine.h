// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The context the engine's start gives to the models whose cache it plans with a simple formula (Ministral, the rest)
#pragma once

#include <cstdint>
#include <string>

#include "core/plan.h"

namespace tona::install {

// Ministral: the Mac, CUDA and HIP formulas, elsewhere what the weights and the reserve leave
int64_t other_engine_ctx(const std::string& backend, const Settings& s, int64_t card, int64_t wanted);

}  // namespace tona::install
