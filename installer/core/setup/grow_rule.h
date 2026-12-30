// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The context the engine's moving-page VMM pool planner (core/memory/grow_plan.h) gives on CUDA for Ornith, Coder,
// Qwen4, and Bolt when pages move on this platform (backends/cuda/vmm/pool_support.h). On Windows and non-VMM/fallback
// paths, grow_rule_ctx stays on the existing fixed-split cache rule (cache_rule_ctx) so the setup never shows more
// than the engine starts with.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/vmm/pool_support.h"
#include "core/plan.h"
#include "core/setup/bolt_files.h"
#include "core/setup/q4_files.h"

namespace tona::install {

// Default minimum VMM allocation granule (2 MiB on current NVIDIA GPUs); engine queries the driver at start.
inline constexpr size_t kSetupDefaultPageGranule = size_t{2} << 20;

// True when the setup may use the moving-page planner (shared rule with the CUDA backend).
constexpr bool setup_pages_move(bool vmm_supported, bool windows) {
    return tona::backend::pages_move(vmm_supported, windows);
}

// Moving-page context for Ornith on CUDA (auto mode only; returns asked when ctx_auto is false).
int64_t ornith_grow_ctx(const Settings& s, int agents, int64_t asked, size_t granule = kSetupDefaultPageGranule);

// Moving-page context for Qwen4 / Coder on CUDA (auto mode only; returns asked when ctx_auto is false).
int64_t q4_grow_ctx(const Settings& s, const Q4File& f, int agents, int64_t asked,
                    size_t granule = kSetupDefaultPageGranule);

// Moving-page context for Bolt on CUDA (auto mode only; returns asked when ctx_auto is false).
int64_t bolt_grow_ctx(const Settings& s, const BoltFile& f, int agents, int64_t asked,
                      size_t granule = kSetupDefaultPageGranule);

// Platform-gated setup context: uses grow_plan/grow_choose when setup_pages_move(vmm_supported, windows) is true,
// and falls back to the fixed-split cache rule otherwise.
int64_t grow_rule_ctx(const Settings& s, int agents, int64_t asked, bool vmm_supported, bool windows,
                      size_t granule = kSetupDefaultPageGranule);

}  // namespace tona::install
