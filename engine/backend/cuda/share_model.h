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
    // cpu_tok: ms per expert for every token of the pass beyond the first (the experts of a pass share its misses, one
    // call computes all of its tokens: 0.014 ms per expert and token measured, so 6 tokens cost 4 times one)
    double cpu0 = 0, cpu_per = 0, pcie_per = 0, cpu_tok = 0;
    // The same prices while the CPU team spins between the calls (cpu::TeamPool::spinning()); the team changes its wait
    // mode at run time, so a decision uses the prices of the mode it runs in
    double spin_cpu0 = 0, spin_cpu_per = 0, spin_cpu_tok = 0;
    // The prices of a passive team that has not parked (called again within park_us): the calls of a model with short
    // layers; park_us is 0 where the parked prices are the only ones
    double hot_cpu0 = 0, hot_cpu_per = 0, hot_cpu_tok = 0, park_us = 0;
    bool has_spin = false;
    bool valid = false;
    static constexpr double kOverlapLoss = 0.5;

    // The prices with every CPU time multiplied by `s` (the measured load of the CPU, price_track.h)
    ShareModel scaled(double s) const {
        ShareModel m = *this;
        m.cpu0 *= s, m.cpu_per *= s, m.cpu_tok *= s;
        return m;
    }
    // The calibrated time of one CPU call with n experts in a pass of nb tokens
    double cpu_call(int n, double nb) const { return cpu0 + (cpu_per + cpu_tok * (nb - 1)) * n; }

    // The CPU price of one expert in a pass of nb tokens (0 when not calibrated)
    double cpu_one(double nb) const { return valid ? cpu0 + cpu_per + cpu_tok * (nb - 1) : 0.0; }

    // layer_us: the time between two CPU calls as the engine measures it (0: not known yet)
    ShareModel at(bool spinning, double layer_us = 0.0) const {
        ShareModel m = *this;
        if (!spinning && park_us > 0.0 && layer_us > 0.0 && layer_us < park_us) {
            m.cpu0 = hot_cpu0;
            m.cpu_per = hot_cpu_per;
            m.cpu_tok = hot_cpu_tok;
        } else if (spinning && has_spin) {
            m.cpu0 = spin_cpu0;
            m.cpu_per = spin_cpu_per;
            m.cpu_tok = spin_cpu_tok;
        }
        return m;
    }

    double cost(int n, int keep, double nb = 1) const {
        const double cpu = keep > 0 ? cpu0 + (cpu_per + cpu_tok * (nb - 1)) * keep : 0.0;
        const double gpu = pcie_per * (n - keep);
        return std::max(cpu, gpu) + kOverlapLoss * std::min(cpu, gpu);
    }

    // The fixed price of a CPU call is below the copy of one expert (a spinning wait policy: 0.015 against 0.100 ms
    // on the 4090 VM; the passive default measures 0.2 ms): every miss goes to the CPU, behind the hit kernels. The
    // split model mixes CPU and promotion there and loses against all-CPU (research/measurements/
    // 2026-11-30-cuda-coder-offload-4090.md, lever 2).
    bool cheap_cpu_call() const { return valid && cpu0 < pcie_per; }

    // Misses left to the CPU out of n: the cheapest split, the smallest keep on a tie
    int keep_for(int n, double nb = 1) const {
        int best = 0;
        double best_cost = cost(n, 0, nb);
        for (int k = 1; k <= n; ++k) {
            const double c = cost(n, k, nb);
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

// Misses to leave to the CPU out of n (< 0: promote none)
inline int choose_keep(int setting, const ShareModel& m, int n, double nb = 1) {
    if (setting >= 0 || setting == -1) return setting;
    if (m.cheap_cpu_call()) return -1;
    return m.valid ? m.keep_for(n, nb) : 0;
}

}  // namespace tona::cuda
