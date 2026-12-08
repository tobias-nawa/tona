// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure-host decision logic for Mega::vram_tick() (zero HIP dependency, unit-tested on CPU).
// Decouples live AdaptiveVramReserve telemetry and Work-priority slot parking from TONA_VRAM_GOVERNOR so
// Engine::poll_idle_ stays alive and reacts to mid-session desktop VRAM spikes even when the elastic pool is off.
#pragma once

#include <cstddef>
#include <cstdint>

#include "core/memory/kv_pool.h"
#include "core/memory/vram_governor.h"
#include "core/memory/vram_reserve.h"

namespace tona::gpu {

// Keep idle polling alive whenever the elastic governor is active or running outside TONA_DETERMINISTIC=1.
inline bool vram_tick_should_poll(bool elastic_active, bool deterministic) { return elastic_active || !deterministic; }

struct VramTickInput {
    backend::VramObservation obs;
    bool elastic_active = false;
    bool use_fake_free = false;
};

struct VramTickResult {
    bool request_park = false;
    bool gov_rebased = false;
    int elastic_delta = 0;
    int64_t effective_reserve = 0;
};

// Update AdaptiveVramReserve and KvPool from a live VRAM observation, step VramGovernor only when `elastic_active`,
// and evaluate park_request_ unconditionally so Work priority parks idle slots on desktop VRAM spikes.
inline VramTickResult vram_tick_step(backend::AdaptiveVramReserve& reserve, backend::KvPool& pool,
                                     backend::VramGovernor* gov, const VramTickInput& in) {
    VramTickResult out;
    if (!in.use_fake_free) {
        if (in.obs.total_vram_bytes <= 0) return out;
        out.effective_reserve = reserve.observe(in.obs);
        const auto rsnap = reserve.snapshot();
        pool.set_vram_reserve_bytes(static_cast<size_t>(out.effective_reserve), static_cast<size_t>(rsnap.floor_bytes),
                                    static_cast<size_t>(rsnap.observed_other_bytes), rsnap.adaptive);
        if (in.elastic_active && gov) gov->set_reserve(out.effective_reserve);
    }
    int gov_delta = 0;
    if (in.elastic_active && gov) {
        gov_delta = gov->sample(in.obs.free_vram_bytes, in.obs.now_s, false);
        out.gov_rebased = gov->rebased();
    }
    const backend::PoolAction act = pool.evaluate(in.obs.free_vram_bytes, gov_delta, 0);
    out.request_park = act.request_park;
    out.elastic_delta = in.elastic_active ? act.elastic_delta : 0;
    return out;
}

}  // namespace tona::gpu
