// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Adaptive VRAM reserve implementation (issue #180): fast grow on desktop spikes, slow calm-gated decay back toward
// the configured floor, bounded on small GPUs and frozen under TONA_DETERMINISTIC=1.
#include "core/memory/vram_reserve.h"

#include <algorithm>
#include <cmath>

#include "base/env.h"

namespace tona::backend {

namespace {

constexpr int64_t kDecaySnapBytes = 1ll << 20;  // snap to target within 1 MiB so asymptotic decay terminates cleanly

int64_t compute_other_vram(int64_t total_vram, int64_t free_vram, int64_t tona_vram) {
    if (total_vram <= 0) return 0;
    const int64_t used = std::max<int64_t>(0, total_vram - std::max<int64_t>(0, free_vram));
    return std::max<int64_t>(0, used - std::max<int64_t>(0, tona_vram));
}

int64_t clamp_non_negative(int64_t v) { return std::max<int64_t>(0, v); }

}  // namespace

VramReserveConfig VramReserveConfig::from_env(Priority prio, int64_t total_vram_bytes, bool unified,
                                              int64_t default_floor_mb) {
    VramReserveConfig cfg;
    const int64_t base_mb = default_floor_mb >= 0 ? default_floor_mb : priority_policy(prio).vram_reserve_mb;
    const int64_t floor_mb = std::max<int64_t>(0, env::integer("TONA_VRAM_RESERVE_MB", base_mb));
    cfg.floor_bytes = floor_mb << 20;
    cfg.total_vram_bytes = clamp_non_negative(total_vram_bytes);
    cfg.unified = unified;
    const bool det = env::flag("TONA_DETERMINISTIC");
    const bool adapt_env = env::integer("TONA_VRAM_RESERVE_ADAPTIVE", 1) != 0;
    cfg.adaptive = !det && adapt_env && !unified;
    return cfg;
}

AdaptiveVramReserve::AdaptiveVramReserve(VramReserveConfig cfg) { reset(cfg); }

void AdaptiveVramReserve::reset(VramReserveConfig cfg) {
    cfg.floor_bytes = clamp_non_negative(cfg.floor_bytes);
    cfg.total_vram_bytes = clamp_non_negative(cfg.total_vram_bytes);
    cfg.margin_min_bytes = clamp_non_negative(cfg.margin_min_bytes);
    cfg.margin_max_bytes = std::max(cfg.margin_min_bytes, cfg.margin_max_bytes);
    cfg.margin_fraction = std::clamp(cfg.margin_fraction, 0.0, 1.0);
    cfg.max_vram_fraction = std::clamp(cfg.max_vram_fraction, 0.0, 1.0);
    cfg.decay_calm_s = std::max(0.0, cfg.decay_calm_s);
    cfg.decay_tau_s = std::max(1.0, cfg.decay_tau_s);
    cfg.peak_window_s = std::max(0.0, cfg.peak_window_s);
    cfg.calm_jitter_bytes = clamp_non_negative(cfg.calm_jitter_bytes);
    cfg_ = cfg;
    total_vram_bytes_ = cfg_.total_vram_bytes;
    observed_other_bytes_ = 0;
    peak_other_bytes_ = 0;
    effective_reserve_bytes_ = cfg_.floor_bytes;
    calm_baseline_other_ = 0;
    peak_at_s_ = 0.0;
    calm_since_s_ = -1.0;
    last_sample_s_ = 0.0;
    has_sample_ = false;
}

int64_t AdaptiveVramReserve::compute_margin(int64_t other_bytes) const {
    if (other_bytes <= 0) return 0;
    const auto scaled = static_cast<int64_t>(std::llround(static_cast<double>(other_bytes) * cfg_.margin_fraction));
    return std::clamp(scaled, cfg_.margin_min_bytes, cfg_.margin_max_bytes);
}

// The reserve is the memory that stays free after the load, as room for the other programs to grow. It never exceeds
// half the card (an explicit higher floor still wins) and, without a known card size, the largest margin.
int64_t AdaptiveVramReserve::compute_cap() const {
    if (total_vram_bytes_ <= 0) return std::max(cfg_.floor_bytes, cfg_.margin_max_bytes);
    const auto frac_cap =
        static_cast<int64_t>(std::llround(static_cast<double>(total_vram_bytes_) * cfg_.max_vram_fraction));
    return std::max(cfg_.floor_bytes, frac_cap);
}

void AdaptiveVramReserve::update_peak(int64_t other_bytes, double now_s) {
    if (!has_sample_ || other_bytes >= peak_other_bytes_) {
        peak_other_bytes_ = other_bytes;
        peak_at_s_ = now_s;
        return;
    }
    if (now_s - peak_at_s_ <= cfg_.peak_window_s) return;
    const double decay_start = peak_at_s_ + cfg_.peak_window_s;
    const double prev_t = std::max(last_sample_s_, decay_start);
    const double dt = std::max(0.0, now_s - prev_t);
    if (dt <= 0.0) return;
    const double alpha = std::exp(-dt / cfg_.decay_tau_s);
    const double next = static_cast<double>(other_bytes) + static_cast<double>(peak_other_bytes_ - other_bytes) * alpha;
    int64_t next_i = static_cast<int64_t>(std::llround(next));
    if (next_i - other_bytes <= kDecaySnapBytes) next_i = other_bytes;
    peak_other_bytes_ = std::max(other_bytes, next_i);
}

void AdaptiveVramReserve::decay_toward(int64_t target, int64_t other_bytes, double now_s) {
    if (calm_since_s_ < 0.0) {
        calm_since_s_ = now_s;
        calm_baseline_other_ = other_bytes;
        return;
    }
    if (other_bytes > calm_baseline_other_ + cfg_.calm_jitter_bytes) {
        calm_since_s_ = now_s;
        calm_baseline_other_ = other_bytes;
        return;
    }
    calm_baseline_other_ = std::min(calm_baseline_other_, other_bytes);
    if (now_s - calm_since_s_ < cfg_.decay_calm_s) return;
    const double decay_start = calm_since_s_ + cfg_.decay_calm_s;
    const double prev_t = has_sample_ ? std::max(last_sample_s_, decay_start) : decay_start;
    const double dt = std::max(0.0, now_s - prev_t);
    if (dt <= 0.0) return;
    const double alpha = std::exp(-dt / cfg_.decay_tau_s);
    const double next = static_cast<double>(target) + static_cast<double>(effective_reserve_bytes_ - target) * alpha;
    int64_t next_i = static_cast<int64_t>(std::llround(next));
    if (next_i - target <= kDecaySnapBytes) next_i = target;
    effective_reserve_bytes_ = std::max(target, next_i);
}

int64_t AdaptiveVramReserve::observe(const VramObservation& obs) {
    if (cfg_.unified) {
        observed_other_bytes_ = 0;
        peak_other_bytes_ = 0;
        effective_reserve_bytes_ = cfg_.floor_bytes;
        last_sample_s_ = obs.now_s;
        has_sample_ = true;
        return effective_reserve_bytes_;
    }
    if (obs.total_vram_bytes > 0) total_vram_bytes_ = obs.total_vram_bytes;
    const int64_t other = compute_other_vram(total_vram_bytes_, obs.free_vram_bytes, obs.tona_vram_bytes);
    observed_other_bytes_ = other;
    if (!cfg_.adaptive) {
        peak_other_bytes_ = std::max(peak_other_bytes_, other);
        effective_reserve_bytes_ = cfg_.floor_bytes;
        last_sample_s_ = obs.now_s;
        has_sample_ = true;
        return effective_reserve_bytes_;
    }
    update_peak(other, obs.now_s);
    const int64_t cap = compute_cap();
    // What the other programs hold is already missing from the free figure, so the headroom is their growth margin and
    // not their use again (a card with 9 GB held by others keeps its remaining memory for Tona).
    const int64_t demand = compute_margin(other);
    const int64_t target = std::clamp(std::max(cfg_.floor_bytes, demand), cfg_.floor_bytes, cap);
    if (target >= effective_reserve_bytes_) {
        effective_reserve_bytes_ = target;
        calm_since_s_ = -1.0;
    } else {
        decay_toward(target, other, obs.now_s);
    }
    last_sample_s_ = obs.now_s;
    has_sample_ = true;
    return effective_reserve_bytes_;
}

VramReserveSnapshot AdaptiveVramReserve::snapshot() const {
    return {cfg_.floor_bytes, observed_other_bytes_, peak_other_bytes_, effective_reserve_bytes_, adaptive()};
}

int64_t startup_vram_reserve_bytes(const VramReserveConfig& cfg, int64_t free_vram_bytes, int64_t tona_vram_bytes) {
    AdaptiveVramReserve tracker(cfg);
    return tracker.observe({cfg.total_vram_bytes, free_vram_bytes, tona_vram_bytes, 0.0});
}

}  // namespace tona::backend
