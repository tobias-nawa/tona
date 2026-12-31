// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// When the expert prefetch does not pay, two tests. (1) The copy of one expert costs more than kRatio of the time one
// layer takes at this pass width. Then a prefetched expert occupies the link for a good part of the layer it should
// hide behind, and the copies of the misses that the layer needs wait behind it. Measured
// (research/measurements/2026-11-30-cuda-expert- cache-4090.md): copy / layer time 0.07 to 0.24 (RTX 4090: Bolt, Coder,
// Ornith) +5 to +12 % from the prefetch, 0.41 to 0.49 (RTX 5060 Ti, Ornith) -6 to -8 % with 1, 2 and 4 copies. The
// layer time is measured while the engine runs (the time between the plans of consecutive layers of a pass), so the
// rule follows the GPU, the link and the pass width. (2) The copy costs more than kCpuRatio of what the CPU needs for
// the same expert: then the miss is cheap anyway (RTX 5060 Ti: Coder copy 0.156 against CPU 0.149 + 0.498 ms, prefetch
// +8.7 %; Ornith 0.146 against 0.17 + 0.034 ms, prefetch -6 %; RTX 4090 passive: copy 0.05 to 0.10 against 0.28 ms, +5
// to +12
// %). Host only, so the unit test covers it.
#pragma once
#include <chrono>
#include <cstdint>

namespace tona::backend {

inline double steady_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class PrefetchGate {
public:
    static constexpr double kRatio = 0.3;
    static constexpr double kCpuRatio = 0.5;
    static constexpr int kWidths = 9;  // pass widths 1 .. 8, index 0 unused

    // At the plan of layer `layer` of a pass of nb tokens, now_ms on any monotonic clock
    void tick(uint32_t layer, int nb, double now_ms) {
        if (nb >= 1 && nb < kWidths && layer == last_layer_ + 1 && nb == last_nb_) {
            const double dt = now_ms - last_ms_;
            if (dt > 0.0 && dt < kStallMs)
                layer_ms_[nb] = layer_ms_[nb] == 0.0 ? dt : layer_ms_[nb] + kAlpha * (dt - layer_ms_[nb]);
        }
        last_layer_ = static_cast<int64_t>(layer);
        last_nb_ = nb;
        last_ms_ = now_ms;
    }

    // true while the copies are worth their link time; true as long as nothing is measured. cpu_ms is the CPU price of
    // one miss at this width (0: not calibrated). When cpu_keep == 0, misses are promoted to the GPU rather than run on
    // the CPU, so the CPU-price comparison does not apply.
    bool allow(double copy_ms, double cpu_ms, int nb, int cpu_keep = 1) const {
        if (copy_ms <= 0.0 || disabled_) return true;
        if (cpu_keep != 0 && cpu_ms > 0.0 && copy_ms > kCpuRatio * cpu_ms) return false;
        if (nb < 1 || nb >= kWidths || layer_ms_[nb] == 0.0) return true;
        return copy_ms <= kRatio * layer_ms_[nb];
    }

    // TONA_CUDA_PREFETCH_GATE=0: the prefetch always runs (for the A/B runs of the rule)
    void disable() { disabled_ = true; }
    // The layer time of the last pass width (0: none measured yet)
    double recent_layer_ms() const { return layer_ms(last_nb_); }
    double layer_ms(int nb) const { return nb >= 1 && nb < kWidths ? layer_ms_[nb] : 0.0; }

private:
    static constexpr double kAlpha = 0.05;
    static constexpr double kStallMs =
        20.0;  // a layer step longer than this is a stall (load, a page fault), not a sample
    bool disabled_ = false;
    double layer_ms_[kWidths] = {};
    int64_t last_layer_ = -2;
    int last_nb_ = 0;
    double last_ms_ = 0.0;
};

}  // namespace tona::backend
