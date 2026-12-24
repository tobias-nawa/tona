// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the device ring of the host experts (models/inkling/host_ring.h) costs the plan: the bytes of its two slots and
// of the pointer tables, and the seconds its copies take per pass, from the experts each layer has in VRAM. The backend
// sizes the ring from the same numbers (ik_host_ring.cu), so the planned bytes are the allocated ones.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "models/inkling/host_ring.h"

namespace tona::inkling {

struct RingShape {
    int n_layer = 0, loop_start = 0, loop_end = 0, loop_count = 1, n_expert = 0;
    std::vector<int64_t> layer_bytes;   // gate and down bytes of each layer's experts
    std::vector<int64_t> tensor_bytes;  // the larger of the two tensors of each layer
    // visits of a layer in one pass: the looped core runs loop_count times, the outer layers once
    int wide_graphs = 0;              // captured graphs of the wide passes (pass_choice.h cuda_wide_graph_count)
    double pass_compute_seconds = 0;  // one prefill pass of the chosen width at the all-resident rate
    int visits(int layer) const { return layer >= loop_start && layer < loop_end ? std::max(1, loop_count) : 1; }
};

// Bytes of the experts that are not in VRAM, summed over the layer visits of one pass
inline double missing_bytes_per_pass(const RingShape& s, const std::vector<int>& slots) {
    double bytes = 0;
    for (int l = 0; l < s.n_layer && l < (int)slots.size(); ++l) {
        const int missing = s.n_expert - slots[(size_t)l];
        if (missing > 0) bytes += (double)s.visits(l) * (double)s.layer_bytes[(size_t)l] / s.n_expert * missing;
    }
    return bytes;
}

struct RingNeed {
    int64_t bytes = 0;        // two slots plus the pointer tables; 0 when no expert is missing
    double copy_seconds = 0;  // the link time of the missing bytes of one pass
    int parts = 1;
};

// `slots[l]` experts of layer l are in VRAM; `link` is the host-to-device rate in bytes per second (0: unmeasured, the
// copies then cost nothing and the ring is one part); `shared_bytes` = what the cache and the ring share in the plan
// (ring_parts; 0: one part)
inline RingNeed ring_need(const RingShape& s, const std::vector<int>& slots, double link, double shared_bytes = 0.0) {
    RingNeed r;
    int most_missing = 0;
    double missing_bytes = 0, eb = 0;
    size_t visits = 0;
    std::vector<int> per_visit;
    for (int l = 0; l < s.n_layer && l < (int)slots.size(); ++l) {
        const int missing = s.n_expert - slots[(size_t)l];
        if (missing <= 0) continue;
        most_missing = std::max(most_missing, missing);
        eb = std::max(eb, (double)s.tensor_bytes[(size_t)l] / s.n_expert);
        for (int v = 0; v < s.visits(l); ++v) {
            per_visit.push_back(missing);
            missing_bytes += (double)s.layer_bytes[(size_t)l] / s.n_expert * missing;
        }
        visits += (size_t)s.visits(l);
    }
    if (most_missing == 0) return r;
    r.copy_seconds = ring_copy_seconds(missing_bytes, link);
    r.parts =
        link > 0 ? ring_parts({r.copy_seconds, eb, shared_bytes, s.pass_compute_seconds, visits, most_missing}) : 1;
    const size_t units = ring_units(per_visit, r.parts);
    r.bytes = (int64_t)(ring_bytes(most_missing, r.parts, eb) + ring_table_bytes(units, s.n_expert)) +
              (int64_t)units * s.wide_graphs * kRingGraphBytesPerUnit;
    return r;
}

}  // namespace tona::inkling
