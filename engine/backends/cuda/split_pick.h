// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The host-only part of the split calibration (attn_calib.h): which candidate wins, and the formula that stands in when
// nothing could be timed. No CUDA, so the host unit test covers it.
#pragma once
#include <algorithm>
#include <cmath>

namespace tona::cuda {

// The smallest score wins; the default keeps a tie within 1 % (a start must not flip the count for noise)
inline int pick_split(const int* counts, const double* scores, int n, int fallback) {
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (scores[i] < scores[best]) best = i;
    for (int i = 0; i < n; ++i)
        if (counts[i] == fallback && scores[i] <= scores[best] * 1.01) return fallback;
    return counts[best];
}

// Model of the dense decode attention (time of a pass in us, fitted on the RTX 4090 and checked on the RTX 5060 Ti,
// research/measurements/2026-12-01-cuda-attn-splits-calibration.md, tools/fit_attn_splits.py): a block walks its
// ctx/splits tokens serially, the blocks run in waves of sms * kOcc, the whole pass cannot read the KV cache faster
// than the memory bandwidth, the combine costs per split. Inputs are hardware and layout quantities only.
struct AttnModel {
    static constexpr double kFixedUs = 3.789;        // launch and combine, independent of the count
    static constexpr double kTokUs = 0.7699;         // per context token of one block, head dim 256
    static constexpr double kBandwidthEff = 0.9359;  // share of the peak bandwidth the kernel reaches
    static constexpr double kCombineUs = 0.009034;   // per split, per pass element and head, head dim 256
    static constexpr int kOcc = 8;                   // resident blocks per SM

    int sms = 0;
    double bandwidth_gbs = 0;
    int n_head = 0, n_kv = 1, head_dim = 256;

    double us(int ctx, int nb, int splits) const {
        const double hd = head_dim / 256.0;
        const double waves = std::ceil(static_cast<double>(splits) * n_kv * nb / (static_cast<double>(sms) * kOcc));
        const double serial = waves * ctx / splits * kTokUs * hd;
        const double floor =
            static_cast<double>(ctx) * n_kv * head_dim * 4 * nb / (bandwidth_gbs * 1e3) / kBandwidthEff;
        return kFixedUs + std::max(serial, floor) + kCombineUs * splits * nb * n_head * hd;
    }
};

// The count of the smallest predicted time summed over the points the calibration times (context, pass width)
inline int split_formula(const AttnModel& m, const int* counts, int n) {
    constexpr int kCtx[] = {2048, 16384, 16384};
    constexpr int kNb[] = {4, 1, 4};
    int best = counts[0];
    double best_us = 1e30;
    for (int i = 0; i < n; ++i) {
        double t = 0;
        for (int p = 0; p < 3; ++p) t += m.us(kCtx[p], kNb[p], counts[i]);
        if (t < best_us) best_us = t, best = counts[i];
    }
    return best;
}

// Continuous SM- and bandwidth-based decode attention split count for Mistral 3 GQA FlashDecoding.
inline int m3_attn_splits(int sm_count, double bw_gbps, int n_head, int n_kv, int head_dim) {
    constexpr int kCands[] = {8, 16, 32};
    if (sm_count <= 0 || bw_gbps <= 0.0 || n_head <= 0 || n_kv <= 0 || head_dim <= 0) return 16;
    return split_formula(AttnModel{sm_count, bw_gbps, n_head, n_kv, head_dim}, kCands, 3);
}

// Continuous SM- and bandwidth-based decode attention split count for Kolibri 1.1 GQA-12 sliding and sparse attention.
inline int kolibri_attn_splits(int sm_count, double bw_gbps, int n_head, int n_kv, int head_dim) {
    constexpr int kCands[] = {8, 16, 32};
    if (sm_count <= 0 || bw_gbps <= 0.0 || n_head <= 0 || n_kv <= 0 || head_dim <= 0) return 16;
    return split_formula(AttnModel{sm_count, bw_gbps, n_head, n_kv, head_dim}, kCands, 3);
}

}  // namespace tona::cuda
