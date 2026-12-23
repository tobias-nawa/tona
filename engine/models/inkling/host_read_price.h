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

// Share of the device bandwidth that a decode pass reaches (CUDA, 16 GB NVIDIA card, 448 GB/s, drafter on, all experts
// resident, 2026-12-23): 1.0 GB of picks and 1.9 GB of dense weights per token in 13.1 ms (24.7 ms per pass at 1.88
// tokens per pass) is 237 GB/s.
inline constexpr double kDecodeBandwidthShare = 0.53;

// Seconds of one token with every expert on the card
inline double resident_seconds_per_token(const HostReadShape& s, double device_bytes_per_s) {
    return (pick_bytes_per_token(s) + dense_bytes_per_token(s)) / (device_bytes_per_s * kDecodeBandwidthShare);
}

// Extra seconds per token when a share of the picks goes to host RAM
inline double extra_seconds_per_token(const HostReadShape& s, double missing_pick_share, double host_bytes_per_s) {
    return missing_pick_share * pick_bytes_per_token(s) / host_bytes_per_s;
}

// Decode speed lost at a share of the picks in host RAM: extra / (resident + extra)
inline double decode_loss(const HostReadShape& s, double missing_pick_share, double device_bytes_per_s,
                          double host_bytes_per_s) {
    const double extra = extra_seconds_per_token(s, missing_pick_share, host_bytes_per_s);
    return extra / (resident_seconds_per_token(s, device_bytes_per_s) + extra);
}

// The loss per unit share at the start of the curve, which the context rule uses (plan_default_context): the slope
inline double loss_per_missing_share(const HostReadShape& s, double device_bytes_per_s, double host_bytes_per_s) {
    return pick_bytes_per_token(s) / host_bytes_per_s / resident_seconds_per_token(s, device_bytes_per_s);
}

}  // namespace tona::inkling
