// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host-only model of how many misses of a layer the CPU should keep: see measure_share in miss_promote.h. No CUDA, so
// the host unit test covers it.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "cpu/team_pool.h"

namespace tona::cuda {

constexpr int kKeepAuto =
    -2;  // TONA_CUDA_CPU_KEEP unset: the split of ShareModel; -1: all on the CPU; k >= 0: k on the CPU

// What a miss costs on each side, measured once at startup (measure_share): the CPU computes `cpu_per` ms per expert
// after a fixed `cpu0` for the call, the copy engine moves one expert in `pcie_per` ms. The two overlap only partly
// (the GPU waits for the copies, the CPU shares the memory controller with them): a pass is charged the longer side
// plus kOverlapLoss of the shorter one.
// Whether the CPU team spins between calls right now (a relaxed load)
inline bool pool_spinning() { return cpu::TeamPool::instance().spinning(); }

struct ShareModel {
    // cpu_tok: ms per expert for the second token that routes to it, measured between 1 and 2 tokens per expert (the
    // experts of a pass share its misses, one call computes all of its tokens); the model applies it to the tokens
    // per missed expert of the pass (tokens_per_miss), which is 1 to 2 for a verify pass, not to its width
    // cpu_nb: ms of a call for every token of the pass beyond the first that no expert uses (the call zeroes and sums
    // the output of every token of the pass), measured with 4 experts of 1 pair each in a pass of 8 tokens
    double cpu0 = 0, cpu_per = 0, pcie_per = 0, cpu_tok = 0, cpu_nb = 0;
    // The same prices while the CPU team spins between the calls (cpu::TeamPool::spinning()); the team changes its wait
    // mode at run time, so a decision uses the prices of the mode it runs in
    double spin_cpu0 = 0, spin_cpu_per = 0, spin_cpu_tok = 0, spin_cpu_nb = 0;
    // The prices of a passive team that has not parked (called again within park_us): the calls of a model with short
    // layers; park_us is 0 where the parked prices are the only ones
    double hot_cpu0 = 0, hot_cpu_per = 0, hot_cpu_tok = 0, hot_cpu_nb = 0, park_us = 0;
    // A promoted miss stays in its slot and can be a hit next time: the CPU call it saves later, as a fraction of the
    // call of one expert (cpu0 + cpu_per), is taken off the price of its copy. 0: the copy is priced as its transfer
    // only
    double promote_reuse = 0;
    bool has_spin = false;
    bool valid = false;
    static constexpr double kOverlapLoss = 0.5;

    // The prices with every CPU time multiplied by `s` (the measured load of the CPU, price_track.h)
    ShareModel scaled(double s) const {
        ShareModel m = *this;
        m.cpu0 *= s, m.cpu_per *= s, m.cpu_tok *= s, m.cpu_nb *= s;
        return m;
    }
    // The calibrated time of one CPU call with n experts that get t tokens each, in a pass of nb tokens
    double cpu_call(int n, double t, int nb = 1) const {
        return cpu0 + cpu_nb * (nb - 1) + (cpu_per + cpu_tok * (t - 1)) * n;
    }

    // The CPU price of one expert in a pass of nb tokens (0 when not calibrated)
    double cpu_one(double nb) const { return valid ? cpu0 + cpu_per + cpu_tok * (nb - 1) : 0.0; }

    // layer_us: the time between two CPU calls as the engine measures it (0: not known yet)
    ShareModel at(bool spinning, double layer_us = 0.0) const {
        ShareModel m = *this;
        if (!spinning && park_us > 0.0 && layer_us > 0.0 && layer_us < park_us) {
            m.cpu0 = hot_cpu0;
            m.cpu_per = hot_cpu_per;
            m.cpu_tok = hot_cpu_tok;
            m.cpu_nb = hot_cpu_nb;
        } else if (spinning && has_spin) {
            m.cpu0 = spin_cpu0;
            m.cpu_per = spin_cpu_per;
            m.cpu_tok = spin_cpu_tok;
            m.cpu_nb = spin_cpu_nb;
        }
        return m;
    }

    double cost(int n, int keep, double t = 1, int nb = 1) const {
        const double cpu = keep > 0 ? cpu_call(keep, t, nb) : 0.0;
        const double gpu = std::max(0.0, pcie_per - promote_reuse * (cpu0 + cpu_per)) * (n - keep);
        return std::max(cpu, gpu) + kOverlapLoss * std::min(cpu, gpu);
    }

    // The fixed price of a CPU call is below the copy of one expert (a spinning wait policy: 0.015 against 0.100 ms
    // on the 4090 VM; the passive default measures 0.2 ms): every miss goes to the CPU, behind the hit kernels. The
    // split model mixes CPU and promotion there and loses against all-CPU (research/measurements/
    // 2026-11-30-cuda-coder-offload-4090.md, lever 2).
    bool cheap_cpu_call() const { return valid && cpu0 < pcie_per; }

    // Misses left to the CPU out of n: the cheapest split, the smallest keep on a tie
    int keep_for(int n, double t = 1, int nb = 1) const {
        int best = 0;
        double best_cost = cost(n, 0, t, nb);
        for (int k = 1; k <= n; ++k) {
            const double c = cost(n, k, t, nb);
            if (c < best_cost) best = k, best_cost = c;
        }
        return best;
    }
};

// One timing of the calibration: the first sample is thrown away (cold pages, thread start), the next `k` are taken and
// their median is the result. A sample above `factor` times the median of the others is a stall (a page fault, a
// descheduled thread) and is taken again, at most `retries` times in all. sample() returns ms. The pages of the
// host experts are cold on a machine with less RAM than the model: the best of three kept one slow value there
// (7.9 ms per expert measured against 0.03 ms warm, research/measurements/2026-11-30-cuda-coder-offload-4090.md).
template <class Sample>
double robust_median(Sample&& sample, int k = 5, int retries = 4, double factor = 3.0) {
    const auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    sample();
    std::vector<double> v;
    v.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) v.push_back(sample());
    for (int r = 0; r < retries; ++r) {
        const double m = median(v);
        const auto bad = std::find_if(v.begin(), v.end(), [&](double x) { return x > factor * m; });
        if (bad == v.end()) break;
        *bad = sample();
    }
    return median(v);
}

// The CPU call of the calibration: the first sample is thrown away, the result is the fastest of the next `k`. Steal of
// a shared host and a descheduled thread only ever add time, so the minimum is the price of a clean call; the median
// kept 0.25 to 0.44 ms against 0.02 + 0.024 ms per expert measured clean, which made the auto split promote every
// miss (research/measurements/2026-11-30-cuda-coder-calibration-4090.md).
template <class Sample>
double robust_min(Sample&& sample, int k = 9) {
    sample();
    double best = sample();
    for (int i = 1; i < k; ++i) best = std::min(best, sample());
    return best;
}

// How many tokens of a pass route to one missed expert on average: the call computes every (token, expert) pair of the
// misses, not every token for every expert, so the per-token price of the model applies to this count (pairs of
// the misses over the distinct missed experts), not to the width of the pass
inline double tokens_per_miss(int64_t pairs, int n_miss) {
    return n_miss > 0 ? std::max(1.0, static_cast<double>(pairs) / n_miss) : 1.0;
}

// The (token, expert) pairs of a CPU call: the weights that are not 0 (cpu_w[b * n + e], 0 = token b does not use e)
inline int64_t pairs_of(const std::vector<float>& w) {
    return std::count_if(w.begin(), w.end(), [](float x) { return x != 0.0f; });
}

// Misses to leave to the CPU out of n (< 0: promote none)
inline int choose_keep(int setting, const ShareModel& m, int n, double t = 1, int nb = 1) {
    if (setting >= 0 || setting == -1) return setting;
    if (m.cheap_cpu_call()) return -1;
    return m.valid ? m.keep_for(n, t, nb) : 0;
}

// Wraps a synthetic calibration expert index into [0, n_expert) so startup share calibration stays in bounds on
// models with fewer than 4 experts.
inline int calibration_expert_index(int i, size_t n_expert) {
    return n_expert > 0 ? static_cast<int>(static_cast<size_t>(i) % n_expert) : 0;
}

// Populates `cpu_exps` for a calibration call of `n` synthetic experts, wrapping indices modulo `n_expert`.
inline void fill_calibration_experts(std::vector<int>& cpu_exps, int n, size_t n_expert) {
    cpu_exps.clear();
    if (n <= 0 || n_expert == 0) return;
    cpu_exps.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) cpu_exps.push_back(calibration_expert_index(i, n_expert));
}

}  // namespace tona::cuda
