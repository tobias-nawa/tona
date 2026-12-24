// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Live VRAM telemetry, Work-priority idle slot parking, and optional elastic slot pool (TONA_VRAM_GOVERNOR=1,
// docs/architecture/expert-tiers.md section 5a). Runs on the engine thread between passes and while idle when no
// kernel is in flight: hipMemUnmap waits until the device is idle, so it must never run while k_mega is active.
#include <cstdio>

#include "backends/hip/platform/vram_tick_logic.h"
#include "backends/hip/runtime/mega.h"
#include "backends/hip/runtime/mega_util.h"
#include "base/env.h"

namespace tona::gpu {

namespace {

bool read_vram_tick_input(const ElasticPool& P, size_t vram, double now, bool elastic_active, VramTickInput& in) {
    in.elastic_active = elastic_active;
    in.use_fake_free = elastic_active && P.fake_on();
    if (in.use_fake_free) {
        in.obs = {0, P.fake_free(now), static_cast<int64_t>(vram), now};
        return true;
    }
    const VramSysfs vm = vram_info_sysfs();
    if (vm.total <= 0) return false;
    in.obs = {vm.total, vm.free, static_cast<int64_t>(vram), now};
    return true;
}

void log_governor_rebase(int64_t free_bytes) {
    static bool logged = false;
    if (logged) return;
    logged = true;
    std::fprintf(stderr, "VRAM governor: the first sample (%.0f MB free) was below the shrink mark, rebased\n",
                 free_bytes / 1e6);
}

}  // namespace

bool Mega::vram_tick() {
    loan_.check_pass();  // every pass and every prefill group starts here: none while the image encoder holds slots
    pin_tier_.tick(*this);
    ElasticPool& P = elastic_;
    const bool elastic_active = P.on() && P.governing();
    if (!vram_tick_should_poll(elastic_active, env::flag("TONA_DETERMINISTIC"))) return false;
    const double now = P.now();
    if (!P.due(now)) return true;
    // A pass, a prefill loan or an uncommitted pass in flight: not now (the next tick is 250 ms later). hipStreamQuery
    // does not block. The stream is the one k_mega runs on.
    if (!pf_loans_.empty() || awaiting_commit_ || hipStreamQuery(nullptr) != hipSuccess) return true;
    VramTickInput in;
    if (!read_vram_tick_input(P, vram_, now, elastic_active, in)) return true;
    backend::VramGovernor* gov = elastic_active ? &P.governor() : nullptr;
    const VramTickResult res = vram_tick_step(vram_reserve_, kv_pool_, gov, in);
    if (res.gov_rebased) log_governor_rebase(in.obs.free_vram_bytes);
    if (res.request_park) park_request_ = true;
    if (!elastic_active || res.elastic_delta == 0) return true;
    prefetch_drain();  // no copy into a slot may be in flight
    P.step(cache_, res.elastic_delta, now, in.obs.free_vram_bytes);
    slot_map_dirty_ = true;
    kv_pool_.set_elastic(P.live_generations(), elastic_steps_);
    return true;
}

}  // namespace tona::gpu
