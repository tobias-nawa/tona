// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The device ring of the experts that wait in host RAM (CUDA, wide passes): a pass copies the missing experts of each
// layer over the link in parts into two device slots while the GEMM of the part before computes. The sizes and the time
// here are the one function that the backend (to size its slots) and the planner (to budget the bytes and price a pass)
// share; all inputs are plain numbers.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "models/inkling/vram_plan.h"

namespace tona::inkling {

// Time of one copy part that is not copying: the launches of the part's GEMM and the event hand-over between the two
// streams. Measured with the ring in parts of 24, 18 and 5 experts (41 passes of a 20,905-token prompt in 18.0, 18.4
// and 19.5 s, RTX 5060 Ti on PCIe 4.0 x8, 2026-12-23): 0.14 and 0.11 ms per extra part.
inline constexpr double kRingUnitSeconds = 1.2e-4;
// The share of a pass's copy time that its compute does not hide, from the pass times at widths 512, 1,024 and 2,048
// (0.449, 0.70, 1.28 s) against the all-resident prefill rate of 1,889 tok/s: an intercept of about 0.17 s over a copy
// time of 0.28 s. One card; a second hold size is to confirm it. That fit: no drafter, 4 ring parts per layer (fixed),
// 4 GiB held, 20,905 tokens. A later pair with the drafter on, 3 parts per layer chosen by the plan, 4 GiB held, 20,905
// tokens (prefill 20.2 s at 512, 15.4 s at 1,024, link 14.2 GB/s) gives an extra time per pass of 0.185 and 0.212 s
// over copy times of 0.21 and 0.23 s: a share of 0.87 and 0.91. The cases differ (drafter, parts, widths), so the
// constant stays; the default case, drafter on, is the one with the higher share, and a formula of the pass width is
// the open follow-up. The copy time is the bytes of the missing experts over the link rate in both.
inline constexpr double kRingExposedShare = 0.6;
// Device memory the driver keeps for the ring's graph nodes: every unit (a part of a gate or down tensor) adds two
// nodes (copy and event) to each captured wide graph. 28 MiB more graph memory for 480 units in 4 wide graphs
// (8 GiB held start, 16 GB card, 244 against 216 MiB with the ring off; one start), so 14.6 KiB a unit and graph.
inline constexpr int64_t kRingGraphBytesPerUnit = 15 * int64_t{1024};
// Rate that stands for a host link that could not be measured, bytes per second: so slow that a pass which has to read
// experts over it never looks good (the decode price uses the same)
inline constexpr double kUnmeasuredHostRate = 1e6;

// Experts of one part (a slot holds one part) for the layer with the most missing experts
inline size_t ring_part_experts(int most_missing, int parts) {
    return most_missing > 0 ? (size_t)((most_missing + std::max(1, parts) - 1) / std::max(1, parts)) : 0;
}

// Device bytes of the two slots; `expert_bytes` = the larger of one expert's gate and down bytes. Zero when no expert
// is missing.
inline double ring_bytes(int most_missing, int parts, double expert_bytes) {
    return 2.0 * (double)ring_part_experts(most_missing, parts) * expert_bytes;
}

// Parts per layer by the exchange the plan makes everywhere else (speed against context 1:1, as for the FP8 copies):
// one more part costs 2 x `visits` x `unit_seconds` of the pass (every visit with missing experts copies its gate and
// down tensor in one more part) and frees ring bytes for the cache. The number of parts is the one that maximizes the
// cache bytes per second of a pass, so the next part is taken exactly while its relative gain in cache exceeds its
// relative cost in time. `shared_bytes` = cache plus ring of the plan, `pass_compute_seconds` = the pass at the
// all-resident rate, `copy_seconds` = missing bytes of a pass / link rate, `visits` = layer visits with missing
// experts in a pass. Without a cache to trade (`shared_bytes` 0: the context is at its request) one part.
struct RingTrade {
    double copy_seconds = 0, expert_bytes = 0, shared_bytes = 0, pass_compute_seconds = 0;
    size_t visits = 0;
    int most_missing = 0;
};

inline int ring_parts(const RingTrade& t, double unit_seconds = kRingUnitSeconds) {
    const int most_missing = t.most_missing;
    const size_t visits = t.visits;
    if (visits == 0 || unit_seconds <= 0.0 || most_missing <= 0 || t.shared_bytes <= 0.0) return 1;
    const double base = t.pass_compute_seconds + kRingExposedShare * t.copy_seconds;
    int best = 1;
    double best_rate = 0.0;
    size_t last_part = 0;
    for (int k = 1; k <= most_missing; ++k) {
        const size_t part = ring_part_experts(most_missing, k);
        if (part == last_part) continue;  // the same slots with more launches: never better
        last_part = part;
        const double cache = t.shared_bytes - ring_bytes(most_missing, k, t.expert_bytes);
        const double rate = cache / (base + 2.0 * (double)visits * (double)k * unit_seconds);
        if (rate > best_rate) best_rate = rate, best = k;
    }
    return best;
}

// Parts the engine uses when the plan reserved memory for `planned`. Bytes fall as parts grow (ring_bytes), so the ring
// is never larger than the reserved one only if the engine takes at least the planned parts: max, not min. A faster
// link than the plan assumed pays 0.12 ms per extra part (kRingUnitSeconds); the context the setup promised comes
// first.
inline int ring_parts_used(int measured, int planned) { return std::max(std::max(1, measured), std::max(1, planned)); }

// Parts in a pass, from the missing experts of each visit that has any (gate and down tensors each)
inline size_t ring_units(const std::vector<int>& missing_per_visit, int parts) {
    size_t u = 0;
    const size_t p = ring_part_experts(*std::max_element(missing_per_visit.begin(), missing_per_visit.end()), parts);
    for (int m : missing_per_visit) u += m > 0 && p > 0 ? 2 * (((size_t)m + p - 1) / p) : 0;
    return u;
}

// One pointer per expert for every part and each of the two slots, in one allocation
inline double ring_table_bytes(size_t units, int n_expert) { return (double)units * 2.0 * (double)n_expert * 8.0; }

// Tokens of a pass from which the ring pays against reading the missing experts straight from mapped host memory: the
// ring copies all the missing bytes of a layer once at `copy_rate`; the direct read fetches the experts the pass picks
// on them, n_used x tokens x host_pick_share picks of one expert's bytes each, at `direct_rate`. Equal at
//   tokens = missing x direct_rate / (copy_rate x n_used x host_pick_share).
// `host_pick_share` is the share of the router's picks that land on the missing experts (the router's own count when
// known, else the uniform share missing / n_expert); `missing` the mean number of missing experts of a layer.
inline int ring_min_tokens(double missing, int n_expert, int n_used, double direct_rate, double copy_rate,
                           double host_pick_share = 0.0) {
    const double share = host_pick_share > 0.0 ? host_pick_share : missing / std::max(1, n_expert);
    if (missing <= 0.0 || n_used <= 0 || share <= 0.0 || copy_rate <= 0.0 || direct_rate <= 0.0) return 1;
    return std::max(1, (int)std::ceil(missing * direct_rate / (copy_rate * n_used * share)));
}

// Seconds the link needs for the missing bytes of one pass
inline double ring_copy_seconds(double missing_bytes_per_pass, double link_bytes_per_second) {
    return link_bytes_per_second > 0.0 ? missing_bytes_per_pass / link_bytes_per_second : 0.0;
}

// Seconds of one prefill pass of `tokens` with the ring: the compute at the all-resident rate plus the part of the copy
// that the compute does not hide
inline double ring_pass_seconds(double tokens, double resident_tokens_per_second, double copy_seconds,
                                double exposed_share = kRingExposedShare) {
    return tokens / resident_tokens_per_second + exposed_share * copy_seconds;
}

}  // namespace tona::inkling
