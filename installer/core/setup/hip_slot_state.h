// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The graphics memory a further conversation commits on HIP when it starts, counted from the list of buffers the engine
// allocates for it (models/<arch>/slot_state.h), not from a measured figure.
#pragma once

#include "core/plan.h"

namespace tona::install {

// In GB for the settings' model with `fallback` where the engine lists nothing for it (other backends, other models)
double hip_slot_vram_gb(const Settings& s, double fallback);

}  // namespace tona::install
