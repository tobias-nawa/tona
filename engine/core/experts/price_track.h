// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The CPU price of a miss while the engine runs. The share model (share_model.h) calibrates it once at start, on an
// idle machine; when other programs load the cores later, a CPU expert call takes 10 ms instead of 0.1 and the model
// keeps sending every miss to the CPU (adaptive wait on the RTX 4090 VM with 26 busy loops: 7 tok/s against 20
// passive). The tracker applies the ratio of measured to calibrated time of the CPU calls as a scale on the CPU prices
// when it leaves the applied scale by a factor of 4 for a few calls in a row (hysteresis, so a single stall does not
// flip the split). The scale never falls below 1: a call is 0.2 to 3.5 times its calibrated time with no load at all
// (a hot team against a team that slept), and a scale that follows this flipped the prefetch rule and the split on and
// off (Bolt bench on the RTX 4090 VM: 7 % slower than with the prefetch off). While the scale is high the copies carry
// the misses and the CPU would never be measured again, so every kProbeEvery layer plans one miss goes to the CPU as a
// probe. Host only, so the unit test covers it.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace tona::backend {

class PriceTracker {
public:
    static constexpr double kFactor = 4.0;      // measured / applied outside [1 / kFactor, kFactor] ...
    static constexpr int kCalls = 3;            // ... for this many calls in a row moves the applied scale
    static constexpr double kProbeScale = 1.5;  // above this scale the CPU is probed
    static constexpr int kProbeEvery = 200;     // layer plans between two probes
    static constexpr double kMaxScale = 1000.0;

    // One CPU miss call: measured and calibrated (scale 1) time of the same call. The applied scale moves when the last
    // kCalls ratios all lie beyond kFactor of it on the same side, to the one nearest to it (a single stall moves
    // nothing).
    void observe(double measured_ms, double calibrated_ms) {
        since_cpu_ = 0;
        if (measured_ms <= 0.0 || calibrated_ms <= 0.0) return;
        last_[n_++ % kCalls] = measured_ms / calibrated_ms;
        if (log_ && since_log_++ % 20 == 0)
            std::fprintf(stderr, "PRICETRACK t=%.2fs call %.3f ms vs %.3f ms calibrated, scale %.2f\n", seconds(),
                         measured_ms, calibrated_ms, applied_);
        if (n_ < kCalls) return;
        const double lo = *std::min_element(last_, last_ + kCalls), hi = *std::max_element(last_, last_ + kCalls);
        const double before = applied_;
        if (lo > applied_ * kFactor)
            applied_ = std::min(lo, kMaxScale);
        else if (applied_ > 1.0 && hi < applied_ / kFactor)
            applied_ = std::max(hi, 1.0);
        if (log_ && applied_ != before)
            std::fprintf(stderr, "PRICETRACK t=%.2fs scale %.2f -> %.2f (last ratios %.2f %.2f %.2f)\n", seconds(),
                         before, applied_, last_[0], last_[1], last_[2]);
    }
    // At every layer plan: counts the plans since the CPU was measured
    void plan() { ++since_cpu_; }

    // The factor on the calibrated CPU prices
    double scale() const { return applied_; }
    // A loaded CPU is measured again once in a while, even when the copies carry all misses
    // The probe was taken: logged under TONA_ROUTE_WAIT
    void probed() const {
        if (log_) std::fprintf(stderr, "PRICETRACK t=%.2fs probe at scale %.2f\n", seconds(), applied_);
    }
    bool probe_due() const { return applied_ > kProbeScale && since_cpu_ >= kProbeEvery; }

private:
    static double seconds() {
        static const auto t0 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    bool log_ = std::getenv("TONA_ROUTE_WAIT") != nullptr;
    double applied_ = 1.0;
    double last_[kCalls] = {};
    int n_ = 0;
    int since_cpu_ = 0;
    int since_log_ = 0;
};

}  // namespace tona::backend
