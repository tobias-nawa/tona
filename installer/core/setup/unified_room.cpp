// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Mac's room for a model: the same function the engine checks its start against (core/memory/unified_pool.h)
#include <algorithm>
#include <cstdint>

#include "core/memory/priority.h"
#include "core/memory/unified_pool.h"
#include "core/memory/vram_reserve.h"
#include "core/setup/kv_plan.h"

namespace tona::install {

namespace {
constexpr double GB = 1e9;
}  // namespace

double unified_room_gb(const Settings& s) {
    const double pool = s.ram_gb > 0 ? std::min(s.vram_gb, s.ram_gb) : s.vram_gb;
    // 0 is not a reading on a Mac (the desktop always holds some): the idle desktop's bound then stands in
    const int64_t others = s.vram_used_gb > 0 ? static_cast<int64_t>(s.vram_used_gb * GB) : -1;
    const backend::VramReserveConfig cfg = backend::VramReserveConfig::from_env(
        backend::priority_of(s.priority), static_cast<int64_t>(s.vram_total_gb * GB));
    return static_cast<double>(
               backend::unified_usable_bytes(static_cast<int64_t>(pool * GB), others, cfg.floor_bytes)) /
           GB;
}

}  // namespace tona::install
