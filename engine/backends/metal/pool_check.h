// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One pool for the weights, buffers and cache on a Mac: the smaller of the GPU working set and the RAM left after the
// engine's reserve (models/inkling/vram_geometry.h, unified_pool_bytes). A load that holds more is refused with a plain
// sentence (core/memory/memory_refusal.h) instead of swapping the Mac. TONA_METAL_POOL_CHECK=0 turns it off.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

#include "base/env.h"
#include "core/memory/budget.h"
#include "core/memory/memory_refusal.h"
#include "core/memory/priority.h"
#include "core/memory/unified_pool.h"
#include "models/inkling/vram_geometry.h"

namespace tona::metal {

struct PoolUse {
    const char* model;
    int64_t needed;       // weights, buffers and the cache the load allocated (or the model's own count of its peak)
    int64_t working_set;  // MTLDevice.recommendedMaxWorkingSetSize
    int64_t others;       // GPU memory of other programs before our load (gpu_in_use.h), -1: not readable
    int64_t ctx = 0, per_pos = 0;  // the context and its bytes per position, for the context that would fit
};

// test only: the working set of a smaller Mac, to try its plan on this one
inline int64_t test_working_set(int64_t working_set) {
    const int64_t mb = env::integer("TONA_TEST_METAL_WORKING_SET_MB", 0);
    return mb > 0 ? mb << 20 : working_set;
}

inline int64_t pool_bytes(int64_t working_set) {
    const double ram_gb = backend::total_ram_bytes() / 1e9;
    return inkling::unified_pool_bytes(working_set, (int64_t)backend::total_ram_bytes(),
                                       (int64_t)(backend::effective_ram_reserve_gb(backend::priority(), ram_gb) * 1e9));
}

// What a start may hold: the pool less other programs (at least an idle desktop) and the margin
inline int64_t usable_bytes(int64_t working_set, int64_t others) {
    return backend::unified_usable_bytes(pool_bytes(test_working_set(working_set)), others,
                                         backend::vram_reserve_bytes(backend::priority()));
}

// Above the line where other programs and the margin leave room (core/memory/unified_pool.h) a start still runs, so a
// context set by hand is honored; one line says by how much it is over and what would fit
inline void warn_if_slow(const PoolUse& u, int64_t pool) {
    if (u.others < 0)
        std::fprintf(stderr,
                     "Metal: the GPU memory of other programs could not be read; counting %.2f GB, an idle "
                     "desktop\n",
                     (double)backend::kIdleDesktopGpuBytes / 1e9);
    const int64_t usable =
        backend::unified_usable_bytes(pool, u.others, backend::vram_reserve_bytes(backend::priority()));
    if (u.needed <= usable) return;
    const int64_t over = u.needed - usable;
    std::fprintf(stderr,
                 "Metal: %s holds %.2f GB more than the GPU memory left beside other programs (%.2f GB); answers can "
                 "become several times slower",
                 u.model, (double)over / 1e9, (double)usable / 1e9);
    // what to do, in the unit `tona config set context` takes (whole K, core/context_plan.cpp parse_context)
    const int64_t fit =
        u.per_pos > 0 && u.ctx > 0 ? std::max<int64_t>(0, u.ctx - (over + u.per_pos - 1) / u.per_pos) : 0;
    if (fit >= 1024)
        std::fprintf(stderr,
                     ". A context of %lld would fit: close other programs that use the GPU, or run `tona config set "
                     "context %lldK`",
                     (long long)fit, (long long)(fit / 1024));
    else
        std::fprintf(stderr, ". Close other programs that use the GPU");
    std::fprintf(stderr, "\n");
}

// Throws the refusal when the start exceeds the pool; above the line of other programs and the margin it warns
inline void refuse_if_pool_short(const PoolUse& in) {
    if (env::integer("TONA_METAL_POOL_CHECK", 1) == 0) return;
    PoolUse u = in;
    u.working_set = test_working_set(u.working_set);
    const int64_t pool = pool_bytes(u.working_set);
    if (!inkling::unified_pool_short(u.needed, pool)) return warn_if_slow(u, pool);
    backend::MemoryRefusal r;
    r.model = u.model;
    r.what = "memory";
    r.machine = "Mac";
    r.limit = backend::MemoryLimit::SystemGrant;
    r.needed_bytes = u.needed;
    r.free_bytes = r.total_bytes = pool;
    throw std::runtime_error(backend::memory_refusal_text(r));
}

}  // namespace tona::metal
