// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The VRAM budget and plan of the Inkling CUDA backend, the choice of the prefill chunk, and the choice of the drafter
// (what the load of ik_backend.cu asks before it allocates anything).
#pragma once
#include <algorithm>
#include <cstdio>

#include "backends/cuda/device.h"
#include "backends/cuda/models/inkling2/ik_forward.h"
#include "backends/cuda/models/inkling2/ik_vram_plan.h"
#include "core/backend_types.h"
#include "models/inkling/inkling2_loop.h"

namespace tona::cuda {

inline void ik_log_offload(const Inkling2Hparams& h, const IkVramPlan& plan, int avg_slots, size_t vram_b,
                           size_t host_b) {
    if (host_b == 0) return;
    const auto& by_l = plan.vram_experts_by_layer;
    const int core_e = h.loop_start < by_l.size() ? by_l[h.loop_start] : avg_slots;
    const int outer_e = !by_l.empty() ? by_l[0] : avg_slots;
    std::fprintf(stderr,
                 "inkling offload: core %d/%d, outer %d/%d experts/layer in VRAM (avg %d, %.2f GB total), %.2f "
                 "GB in host RAM\n",
                 core_e, (int)h.n_expert, outer_e, (int)h.n_expert, avg_slots, (double)vram_b / 1e9,
                 (double)host_b / 1e9);
}

inline const backend::PassCosts& ik_dspark_pass_costs() {
    static const backend::PassCosts kCosts = [] {
        backend::PassCosts c{};
        // Measured on RTX 4090 with DSpark Q8_0 (research/measurements/2026-12-02-inkling-dspark-cuda-4090.md):
        // decode(1) 7.2 ms, verify(4) 13.3 ms, verify(8) 20.4 ms, draft(4) 1.8 ms
        const double dp[] = {0.0, 7.2, 9.5, 11.4, 13.3, 15.1, 16.9, 18.7, 20.4};
        for (int i = 0; i <= std::min(backend::BMAX, 8); ++i) c.dflash_pass[i] = dp[i];
        c.dflash_drf = 1.8;
        c.dflash_gate = false;
        return c;
    }();
    return kCosts;
}

IkVramBudget ik_make_budget(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, int pass,
                            bool has_drafter = false);
IkVramPlan ik_make_plan(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, int pass,
                        bool has_drafter = false);
bool ik_enable_drafter(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, bool requested);
int ik_choose_pass(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, bool has_drafter = false);

}  // namespace tona::cuda
