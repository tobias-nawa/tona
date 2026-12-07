// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The elastic slot pool follows the free VRAM (TONA_VRAM_GOVERNOR=1, docs/architecture/expert-tiers.md section 5a).
// Runs on the engine thread at the start of a pass, when no kernel is in flight: hipMemUnmap waits until the device is
// idle, so it must never be called while k_mega runs or waits for the CPU.
#include <cstdio>

#include "backends/hip/runtime/mega.h"
#include "backends/hip/runtime/mega_util.h"
#include "base/env.h"

namespace tona::gpu {

bool Mega::vram_tick() {
    ElasticPool& P = elastic_;
    if (!P.on() || !P.governing()) return false;
    const double now = P.now();
    if (!P.due(now)) return true;
    // A pass, a prefill loan or an uncommitted pass in flight: not now (the next tick is 250 ms later). hipStreamQuery
    // does not block. The stream is the one k_mega runs on.
    if (!pf_loans_.empty() || awaiting_commit_ || hipStreamQuery(nullptr) != hipSuccess) return true;
    int64_t free_bytes = 0;
    backend::VramGovernor& gov = P.governor();
    if (P.fake_on()) {
        free_bytes = P.fake_free(now);
    } else {
        const VramSysfs vm = vram_info_sysfs();
        free_bytes = vm.free;
        const int64_t eff = vram_reserve_.observe({vm.total, vm.free, static_cast<int64_t>(vram_), now});
        const auto rsnap = vram_reserve_.snapshot();
        kv_pool_.set_vram_reserve_bytes(static_cast<size_t>(eff), static_cast<size_t>(rsnap.floor_bytes),
                                        static_cast<size_t>(rsnap.observed_other_bytes), rsnap.adaptive);
        gov.set_reserve(eff);
    }
    const int n = gov.sample(free_bytes, now, false);
    static bool logged = false;
    if (gov.rebased() && !logged) {
        logged = true;
        std::fprintf(stderr, "VRAM governor: the first sample (%.0f MB free) was below the shrink mark, rebased\n",
                     free_bytes / 1e6);
    }
    const backend::PoolAction act = kv_pool_.evaluate(free_bytes, n, 0);
    if (act.request_park) park_request_ = true;
    if (act.elastic_delta == 0) return true;
    prefetch_drain();  // no copy into a slot may be in flight
    P.step(cache_, act.elastic_delta, now, free_bytes);
    slot_map_dirty_ = true;
    kv_pool_.set_elastic(P.live_generations(), elastic_steps_);
    return true;
}

}  // namespace tona::gpu
