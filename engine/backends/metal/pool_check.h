// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One pool for the weights, buffers and cache on a Mac: the smaller of the GPU working set and the RAM left after the
// engine's reserve (models/inkling/vram_geometry.h, unified_pool_bytes). A load that holds more is refused with a plain
// sentence (core/memory/memory_refusal.h) instead of swapping the Mac. TONA_METAL_POOL_CHECK=0 turns it off.
#pragma once

#include <cstdint>
#include <stdexcept>

#include "base/env.h"
#include "core/memory/budget.h"
#include "core/memory/memory_refusal.h"
#include "core/memory/priority.h"
#include "models/inkling/vram_geometry.h"

namespace tona::metal {

// Throws the refusal when `needed` bytes (weights, buffers and the cache the load allocated) exceed the pool
inline void refuse_if_pool_short(const char* model, int64_t needed, int64_t working_set) {
    if (env::integer("TONA_METAL_POOL_CHECK", 1) == 0) return;
    // test only: the working set of a smaller Mac, to try its plan on this one
    if (const int64_t mb = env::integer("TONA_TEST_METAL_WORKING_SET_MB", 0); mb > 0) working_set = mb << 20;
    const double ram_gb = backend::total_ram_bytes() / 1e9;
    const int64_t pool =
        inkling::unified_pool_bytes(working_set, (int64_t)backend::total_ram_bytes(),
                                    (int64_t)(backend::effective_ram_reserve_gb(backend::priority(), ram_gb) * 1e9));
    if (!inkling::unified_pool_short(needed, pool)) return;
    backend::MemoryRefusal r;
    r.model = model;
    r.what = "memory";
    r.machine = "Mac";
    r.limit = backend::MemoryLimit::SystemGrant;
    r.needed_bytes = needed;
    r.free_bytes = r.total_bytes = pool;
    throw std::runtime_error(backend::memory_refusal_text(r));
}

}  // namespace tona::metal
