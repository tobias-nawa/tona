// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the planner assumes a CPU expert costs. Calibrated at start (us per expert at nb = 1 plus extra us per
// additional token in the pass) or set from the fallback base (60 us). Under CPU load the estimate follows the
// measured time upward (above kDead * base); on a faster CPU or kernel it can also adapt below 1.0 down to kMin.
// Placement is bit-identical (fixed-point sum in op_moe_sum). Used by the HIP planner. The CUDA engine uses
// price_track.h instead, whose scale never falls below 1; the two are kept apart on purpose until a measurement on one
// backend shows that the other rule is as good (core/tests/test_shared_expert_rules.cpp pins the difference).
#pragma once

#include <algorithm>

namespace tona::backend {

// Host side only, no HIP; one instance per Mega, no locking: split_misses (reads, via select) and compute_cpu_experts
// (writes, via cpu_experts) run one after the other in the router loop of Mega::serve_pass, on the thread that called
// it.
class CpuCost {
public:
    // Normal runtime jitter is up to ~1.5x base: below kDead times the base the upward estimate stays at the base so
    // the plan does not flap without real load. When the CPU runs faster than base, ratio_ can fall below 1.0 down to
    // kMin so a faster CPU or kernel takes its fair share of misses.
    static constexpr double kDead = 2.0;
    static constexpr double kMin = 0.15;        // lower ratio floor: prevents collapsing to zero cost
    static constexpr double kMax = 32;          // upper ratio cap: all pinned misses are on the GPU long before
    static constexpr double kRise = 1.0 / 16;   // weight of a sample, about one pass of layers
    static constexpr double kFall = 1.0 / 160;  // decay per skipped layer: the CPU is probed again after ~5 passes

    CpuCost() = default;
    CpuCost(double base_us, bool adaptive, double per_tok_us = 0.0)
        : base_(base_us), per_tok_(std::max(0.0, per_tok_us)), adaptive_(adaptive) {}

    // Unscaled base cost of one CPU expert at nb tokens per pass (us)
    double base_for(int nb) const { return base_ + per_tok_ * std::max(0, nb - 1); }

    // Cost of one CPU expert for the planner (us) at nb tokens per pass
    double us(int nb = 1) const {
        const double b = base_for(nb);
        if (ratio_ < 1.0) return b * std::max(kMin, ratio_);
        return b * std::max(1.0, ratio_ / kDead);
    }

    // A layer's CPU experts took elapsed_us for n experts at nb tokens per pass
    void observe(int n, double elapsed_us, int nb = 1) {
        const double b = base_for(nb);
        if (!adaptive_ || n <= 0 || b <= 0) return;
        const double sample = std::clamp(elapsed_us / n / b, kMin, kMax * kDead);
        ratio_ += kRise * (sample - ratio_);
        ratio_ = std::clamp(ratio_, kMin, kMax * kDead);
    }

    // The planner had pinned misses but sent none to the CPU: decay upward load spikes back toward 1.0 so the CPU is
    // probed again, without erasing a sub-1.0 speedup ratio.
    void skipped() {
        if (!adaptive_) return;
        if (ratio_ > 1.0) ratio_ = std::max(1.0, ratio_ - kFall * (ratio_ - 1.0));
    }

    double ratio() const { return ratio_; }
    double base() const { return base_; }
    double per_tok() const { return per_tok_; }

private:
    double base_ = 60;
    double per_tok_ = 0;
    bool adaptive_ = false;
    double ratio_ = 1;  // measured / base_for(nb), as a moving average
};

// Round robin of the planner: the next pinned miss goes to the GPU if that side would finish no later than the CPU
// with one more expert
inline bool to_gpu(double t_gpu, double t_cpu, double gd_us, double cpu_us) { return t_gpu + gd_us <= t_cpu + cpu_us; }

}  // namespace tona::backend
