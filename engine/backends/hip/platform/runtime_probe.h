// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The first kernel launch of a process loads the code objects of the runtime into VRAM. A planner that reads the free
// memory before that launch plans with memory the runtime then takes.
#pragma once

#include <cstdint>

namespace tona::gpu {

// Launches one empty kernel, waits for it, and returns the VRAM the card's used counter grew by (0 when unreadable).
// Prints one line to stderr. Call it before the free memory is read for a plan.
int64_t load_runtime_and_report();

}  // namespace tona::gpu
