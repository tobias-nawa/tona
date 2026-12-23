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
#include <vector>

#include "models/inkling/vram_plan.h"

namespace tona::inkling {

// Time of one copy part that is not copying: the launches of the part's GEMM and the event hand-over between the two
// streams. Measured with the ring in parts of 24, 18 and 5 experts (41 passes of a 20,905-token prompt in 18.0, 18.4
// and 19.5 s, RTX 5060 Ti on PCIe 4.0 x8, 2026-12-23): 0.14 and 0.11 ms per extra part.
inline constexpr double kRingUnitSeconds = 1.2e-4;
// The share of a pass's copy time that its compute does not hide, from the pass times at widths 512, 1,024 and 2,048
// (0.449, 0.70, 1.28 s) against the all-resident prefill rate of 1,889 tok/s: an intercept of about 0.17 s over a copy
// time of 0.28 s. One card; a second hold size is to confirm it.
inline constexpr double kRingExposedShare = 0.6;

// Parts per layer: every part costs `unit_seconds` on top of the copy, so the parts may grow in number until that
// overhead is the share of the pass that the planner accepts for more context (kContextLossShare). The pass takes as
// long as its copies (`copy_seconds` = missing bytes of a pass / link rate); `visits` = layer visits with missing
// experts in a pass, two tensors (gate, down) per visit.
inline int ring_parts(double copy_seconds, size_t visits, double unit_seconds = kRingUnitSeconds) {
    if (visits == 0 || unit_seconds <= 0.0) return 1;
    const double share = kContextLossShare * copy_seconds / (2.0 * (double)visits * unit_seconds);
    return 1 + (int)std::floor(std::max(0.0, share));
}

// Experts of one part (a slot holds one part) for the layer with the most missing experts
inline size_t ring_part_experts(int most_missing, int parts) {
    return most_missing > 0 ? (size_t)((most_missing + std::max(1, parts) - 1) / std::max(1, parts)) : 0;
}

// Device bytes of the two slots; `expert_bytes` = the larger of one expert's gate and down bytes. Zero when no expert
// is missing.
inline double ring_bytes(int most_missing, int parts, double expert_bytes) {
    return 2.0 * (double)ring_part_experts(most_missing, parts) * expert_bytes;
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
