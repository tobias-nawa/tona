// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a model may hold of a Mac's one memory pool without getting slow: the smaller of the GPU working set and the
// RAM less the engine's reserve, less what other programs hold in GPU memory, less a quarter of the policy's floor.
// Above that line a start still runs, but Metal moves buffers in and out: Ornith on an M1 Max 32 GB decoded 53 tok/s
// with its load plus the others' 0.59 GB under the working set and 6 to 22 tok/s above it
// (research/measurements/2026-12-24-mac-gpu-working-set-cliff.md). The setup and the engine plan with the same
// function.
#pragma once

#include <algorithm>
#include <cstdint>

namespace tona::backend {

// The lower bound for what other programs hold: an idle desktop on an M1 Max 32 GB held 0.49 GB "In use system
// memory" (IOAccelerator PerformanceStatistics, research/measurements/2026-12-24-mac-gpu-working-set-cliff.md); at
// setup time often less is open than later
inline constexpr int64_t kIdleDesktopGpuBytes = 490000000;

// The policy floor (core/memory/priority.h vram_reserve_mb) is the desktop margin of a separate card; the Mac keeps a
// quarter of it (balanced 256, work 512, tona 192 MiB) as the safety beside the measured line, so the user's priority
// keeps its order
inline constexpr int64_t kUnifiedMarginDivisor = 4;

// others: what other programs hold, read before anything of ours is loaded; < 0 when it could not be read
inline int64_t unified_usable_bytes(int64_t pool, int64_t others, int64_t floor_bytes) {
    return std::max<int64_t>(0, pool - std::max(others, kIdleDesktopGpuBytes) - floor_bytes / kUnifiedMarginDivisor);
}

}  // namespace tona::backend
