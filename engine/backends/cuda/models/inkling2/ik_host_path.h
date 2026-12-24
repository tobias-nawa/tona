// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How the experts that wait in host RAM reach a prefill pass, as the plan and the pass choice price it, in one place
// for the engine (ik_backend.cu) and the setup (core/setup/kv_plan.cpp): through the device ring (ik_ring_switch.h on)
// or by direct reads of the mapped block (off). Both fill the same hooks of the budget, so no caller meets an empty
// one.
#pragma once

#include <cstdint>
#include <vector>

#include "backends/cuda/models/inkling2/ik_ring_switch.h"
#include "backends/cuda/models/inkling2/ik_vram_plan.h"
#include "models/inkling/host_ring_plan.h"
#include "models/inkling/pass_choice.h"

namespace tona::cuda {

// `copy_rate`: host-to-device copy rate (bytes per second, 0: unmeasured); `read_rate`: rate at which the kernels read
// the mapped host block directly (0: unmeasured). An unmeasured rate counts as kUnmeasuredHostRate, a price so high
// that the wide pass cannot look good for it. With the ring on, the budget gets its bytes, parts and copy time; with it
// off no ring bytes (the memory goes to experts and context), and the pass price is the direct reads, which no compute
// hides.
inline void ik_set_host_path(const inkling::RingShape& s, IkVramBudget& b, double copy_rate, double read_rate,
                             bool ring_on = ik_host_ring_enabled()) {
    if (ring_on) {
        b.ring_bytes = [s, copy_rate](const std::vector<int>& slots, double shared) {
            return inkling::ring_need(s, slots, copy_rate, shared).bytes;
        };
        b.ring_parts = [s, copy_rate](const std::vector<int>& slots, double shared) {
            return inkling::ring_need(s, slots, copy_rate, shared).parts;
        };
        const double priced = copy_rate > 0.0 ? copy_rate : inkling::kUnmeasuredHostRate;
        b.ring_copy_seconds = [s, priced](const std::vector<int>& slots, double shared) {
            return inkling::ring_need(s, slots, priced, shared).copy_seconds;
        };
        b.host_exposed_share = inkling::kRingExposedShare;
        return;
    }
    b.ring_bytes = nullptr, b.ring_parts = nullptr;
    const double priced = read_rate > 0.0 ? read_rate : inkling::kUnmeasuredHostRate;
    b.ring_copy_seconds = [s, priced](const std::vector<int>& slots, double) {
        return inkling::missing_bytes_per_pass(s, slots) / priced;
    };
    b.host_exposed_share = 1.0;
}

// The prices of the two passes' host experts for the pass choice (models/inkling/pass_choice.h)
inline inkling::PassRates ik_pass_rates(const IkVramBudget& priced, const std::vector<int>& narrow,
                                        const std::vector<int>& wide) {
    inkling::PassRates r;
    r.exposed_share = priced.host_exposed_share;
    if (!priced.ring_copy_seconds) {  // a budget that never set its host path: unpriced reads must not look free
        r.ring_copy_wide = inkling::kUnmeasuredHostRate;
        return r;
    }
    r.ring_copy_narrow = priced.ring_copy_seconds(narrow, 0.0);
    r.ring_copy_wide = priced.ring_copy_seconds(wide, 0.0);
    return r;
}

}  // namespace tona::cuda
