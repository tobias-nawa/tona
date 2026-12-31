// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a routed expert that waits in host RAM costs the decode of Inkling when the GPU reads it over the link: the
// bytes of one token's expert picks over the host read rate of the card, against the time of a token with every expert
// on the card. Same form on every backend; each backend supplies its own host read rate (measured at the start where it
// can be) and its device bandwidth.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <utility>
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
// GB/s, 0.52 of the 10 GB/s that a kernel reads mapped host memory at. CUDA only: HIP reads host experts at the full
// measured link (share 1.0: 6.05 % predicted against 6.2 % measured), so the half on CUDA is a loss inside its pass,
// not a law.
inline constexpr double kDecodeBandwidthShare = 0.53;

// The same share for the experts in host RAM, by the path that reads them. The host part of a decode pass is its time
// minus the resident part, and the share is inversely proportional to it, so the staged row read (rows on,
// backends/cuda/kernels/matvec/matvec_exp_host.h) has the share of the direct kernels times the ratio of the two host
// parts. Source: research/measurements/2026-12-23-cuda-host-rows.md, the width-1 step (Inkling int8, one token per
// pass, 90 expert slots per layer, 8 prompts, ABBA, equal texts): 24.31 ms per pass with rows off (24.39 and 24.22)
// and 20.68 ms with rows on (20.69 and 20.66); the resident part of the pass is 13.1 ms (the measurement named above
// for kDecodeBandwidthShare).
inline constexpr double kHostPassMsDirect = 24.31, kHostPassMsRows = 20.68, kResidentPassMs = 13.1;
inline double decode_host_share(bool rows_on) {
    return rows_on ? kDecodeBandwidthShare * (kHostPassMsDirect - kResidentPassMs) / (kHostPassMsRows - kResidentPassMs)
                   : kDecodeBandwidthShare;
}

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

// The decode share lost for the slots of each layer, as the function the context rule and the pass choice evaluate: the
// host read rate is the one a decode pass reaches (the measured mapped rate times kDecodeBandwidthShare)
inline std::function<double(const std::vector<int>&)> make_decode_loss(HostReadShape s, double device_bytes_per_s,
                                                                       double host_bytes_per_s,
                                                                       std::vector<double> cold_share = {}) {
    // The context rule calls this ten thousand times per plan: what does not depend on the placement (the seconds of a
    // token with every expert resident, the seconds per missing share of each layer) is computed once. The same sum as
    // decode_loss() above, in the same order, so the value is the same.
    const double resident = resident_seconds_per_token(s, device_bytes_per_s);
    std::vector<double> seconds_per_share;
    for (int l = 0; l < s.n_layer && l < (int)s.layer_expert_bytes.size(); l++)
        seconds_per_share.push_back(layer_visits(s, l) * s.n_used * (double)s.layer_expert_bytes[(size_t)l] /
                                    s.n_expert / host_bytes_per_s);
    return [s = std::move(s), resident, seconds = std::move(seconds_per_share),
            cold = std::move(cold_share)](const std::vector<int>& slots) {
        double extra = 0.0;
        for (size_t l = 0; l < seconds.size() && l < slots.size(); l++)
            extra += seconds[l] * missing_pick_share(s, slots[l], cold);
        return extra / (resident + extra);
    };
}

}  // namespace tona::inkling
