// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a routed expert that waits in host RAM costs the decode of Inkling when the GPU reads it over the link: the
// bytes of one token's expert picks over the host read rate of the card, against the time of a token with every expert
// on the card. Same form on every backend; each backend supplies its own host read rate (measured at the start where it
// can be) and its device bandwidth.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tona::inkling {

struct HostReadShape {
    int n_layer = 0, loop_start = 0, loop_end = 0, loop_count = 1;
    int n_expert = 0, n_used = 0;
    int64_t dense_bytes = 0;                  // device weights apart from the routed experts
    std::vector<int64_t> layer_expert_bytes;  // routed expert bytes of each layer (all experts)
};

// Visits of a layer per token: the looped core runs loop_count times
inline double layer_visits(const HostReadShape& s, int layer) {
    return (s.loop_count > 1 && layer >= s.loop_start && layer < s.loop_end) ? s.loop_count : 1.0;
}

// Expert bytes the router's picks read for one token if every pick went to host RAM
inline double pick_bytes_per_token(const HostReadShape& s) {
    double b = 0.0;
    for (int l = 0; l < s.n_layer && l < (int)s.layer_expert_bytes.size() && s.n_expert > 0; l++)
        b += layer_visits(s, l) * s.n_used * (double)s.layer_expert_bytes[(size_t)l] / s.n_expert;
    return b;
}

// Dense weight bytes read for one token (every visit reads the layer's share of them)
inline double dense_bytes_per_token(const HostReadShape& s) {
    double visits = 0.0;
    for (int l = 0; l < s.n_layer; l++) visits += layer_visits(s, l);
    return s.n_layer > 0 ? (double)s.dense_bytes * visits / s.n_layer : 0.0;
}

// Share of the bandwidth of the memory it reads that a decode pass reaches (CUDA, 16 GB NVIDIA card, 448 GB/s, drafter
// on, all experts resident, 2026-12-23): 1.25 GB of picks and 1.93 GB of dense weights per token in 13.1 ms (24.7 ms
// per pass at 1.88 tokens per pass) is 243 GB/s, 0.53 of 448. The same share holds for experts in host RAM: each added
// draft position costs 35 ms at 85 slots (decode-width run), the bytes of one token's missing picks over 35 ms are 5.2
// GB/s, 0.52 of the 10 GB/s that a kernel reads mapped host memory at. One share for both memories.
inline constexpr double kDecodeBandwidthShare = 0.53;

// Seconds of one token with every expert on the card
inline double resident_seconds_per_token(const HostReadShape& s, double device_bytes_per_s) {
    return (pick_bytes_per_token(s) + dense_bytes_per_token(s)) / (device_bytes_per_s * kDecodeBandwidthShare);
}

// The share of a layer's picks that go to host RAM when `slots` of its experts are on the card. `cold_share[n]` is the
// share of the picks on the n least picked experts (pick_order.h); empty: every expert counts the same.
inline double missing_pick_share(const HostReadShape& s, int slots, const std::vector<double>& cold_share) {
    const int missing = std::clamp(s.n_expert - slots, 0, s.n_expert);
    if (missing == 0 || s.n_expert <= 0) return 0.0;
    if ((int)cold_share.size() > missing) return cold_share[(size_t)missing];
    return (double)missing / s.n_expert;
}

// Expert bytes one token reads from host RAM: per layer, its visits times the picks' bytes times the share of its picks
// that miss. The core layers (visited loop_count times) and the outer ones differ, so the same number of missing
// experts costs loop_count times as much in the core.
inline double host_bytes_per_token(const HostReadShape& s, const std::vector<int>& slots_by_layer,
                                   const std::vector<double>& cold_share = {}) {
    double b = 0.0;
    for (int l = 0; l < s.n_layer && l < (int)s.layer_expert_bytes.size() && l < (int)slots_by_layer.size(); l++)
        b += layer_visits(s, l) * s.n_used * (double)s.layer_expert_bytes[(size_t)l] / s.n_expert *
             missing_pick_share(s, slots_by_layer[(size_t)l], cold_share);
    return b;
}

// Extra seconds per token over the host read rate of the card
inline double extra_seconds_per_token(const HostReadShape& s, const std::vector<int>& slots_by_layer,
                                      double host_bytes_per_s, const std::vector<double>& cold_share = {}) {
    return host_bytes_per_token(s, slots_by_layer, cold_share) / host_bytes_per_s;
}

// Decode speed lost with these experts on the card: extra / (resident + extra)
inline double decode_loss(const HostReadShape& s, const std::vector<int>& slots_by_layer, double device_bytes_per_s,
                          double host_bytes_per_s, const std::vector<double>& cold_share = {}) {
    const double extra = extra_seconds_per_token(s, slots_by_layer, host_bytes_per_s, cold_share);
    return extra / (resident_seconds_per_token(s, device_bytes_per_s) + extra);
}

// Loss per unit of the missing share of the expert bytes at the start of the curve, which plan_default_context uses.
// The first experts to leave are the outer layers' (allocate_core_first_bytes), visited once: one missing expert per
// outer layer takes the picks of one visit and frees outer bytes, so
//   slope = (outer visits x n_used / n_expert x outer bytes / host rate / resident s) / (outer bytes / all bytes)
// which reduces to the visits share of the outer layers over their share of the bytes (0.5 for Inkling).
inline double loss_per_missing_share(const HostReadShape& s, double device_bytes_per_s, double host_bytes_per_s,
                                     const std::vector<double>& cold_share = {}) {
    double outer_bytes = 0.0, all_bytes = 0.0, outer_visits_bytes = 0.0;
    for (int l = 0; l < s.n_layer && l < (int)s.layer_expert_bytes.size(); l++) {
        const double b = (double)s.layer_expert_bytes[(size_t)l];
        all_bytes += b;
        if (layer_visits(s, l) > 1.0) continue;
        outer_bytes += b;
        outer_visits_bytes += layer_visits(s, l) * b;
    }
    if (outer_bytes <= 0.0 || all_bytes <= 0.0 || s.n_expert <= 0) return 0.0;
    // one expert of the coldest order (cold_share[1], or 1 / n_expert) leaves each outer layer
    const double one = cold_share.size() > 1 ? cold_share[1] : 1.0 / s.n_expert;
    const double picks = outer_visits_bytes / s.n_expert * s.n_used * one;
    const double missing_share = outer_bytes / s.n_expert / all_bytes;
    return picks / host_bytes_per_s / resident_seconds_per_token(s, device_bytes_per_s) / missing_share;
}

}  // namespace tona::inkling
