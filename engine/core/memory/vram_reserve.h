// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Adaptive VRAM reserve from observed desktop use (issue #180, research/90-adaptive-parameters-audit.md):
// Tracks VRAM held by the desktop compositor, browser, and other apps. The effective reserve is the memory that stays
// free as room for their growth: max(floor, margin of their use), where the margin is 15% clamped to 256 to 512 MiB.
// Their use itself is not part of it, because the free figure already excludes it. Pure host module: unit-tested
// without a GPU.
#pragma once

#include <cstdint>

#include "core/memory/priority.h"

namespace tona::backend {

struct VramReserveConfig {
    int64_t floor_bytes = 1024ll << 20;  // minimum reserve (priority policy or TONA_VRAM_RESERVE_MB)
    int64_t total_vram_bytes = 0;        // 0 = unknown (disables total-VRAM fraction cap)
    bool adaptive = true;                // false when TONA_DETERMINISTIC=1 or TONA_VRAM_RESERVE_ADAPTIVE=0
    bool unified = false;           // true on unified memory (Apple Silicon, integrated GPU): pass-through at floor
    double margin_fraction = 0.15;  // headroom fraction above observed desktop VRAM
    int64_t margin_min_bytes = 256ll << 20;
    int64_t margin_max_bytes = 512ll << 20;
    double max_vram_fraction = 0.50;         // upper fraction of total VRAM (never overrides an explicit higher floor)
    double decay_calm_s = 60.0;              // calm window before reserve decays back toward floor
    double decay_tau_s = 120.0;              // exponential decay time constant after the calm window
    double peak_window_s = 300.0;            // hold window before observed peak starts decaying
    int64_t calm_jitter_bytes = 64ll << 20;  // desktop fluctuation tolerance inside the calm window

    // Build config from priority and environment (TONA_VRAM_RESERVE_MB, TONA_VRAM_RESERVE_ADAPTIVE,
    // TONA_DETERMINISTIC). When default_floor_mb >= 0 it replaces the priority table default (for backend-specific
    // defaults such as headless CUDA) while still honoring explicit TONA_VRAM_RESERVE_MB.
    static VramReserveConfig from_env(Priority prio, int64_t total_vram_bytes = 0, bool unified = false,
                                      int64_t default_floor_mb = -1);
};

struct VramObservation {
    int64_t total_vram_bytes = 0;
    int64_t free_vram_bytes = 0;
    int64_t tona_vram_bytes = 0;
    double now_s = 0.0;
};

struct VramReserveSnapshot {
    int64_t floor_bytes = 0;
    int64_t observed_other_bytes = 0;
    int64_t peak_other_bytes = 0;
    int64_t effective_reserve_bytes = 0;
    bool adaptive = false;
};

class AdaptiveVramReserve {
public:
    explicit AdaptiveVramReserve(VramReserveConfig cfg = {});

    void reset(VramReserveConfig cfg);

    // Feed a new VRAM telemetry sample and return the updated effective reserve in bytes.
    int64_t observe(const VramObservation& obs);

    int64_t floor_bytes() const { return cfg_.floor_bytes; }
    int64_t observed_other_bytes() const { return observed_other_bytes_; }
    int64_t peak_other_bytes() const { return peak_other_bytes_; }
    int64_t effective_reserve_bytes() const { return effective_reserve_bytes_; }
    bool adaptive() const { return cfg_.adaptive && !cfg_.unified; }
    VramReserveSnapshot snapshot() const;

private:
    int64_t compute_margin(int64_t other_bytes) const;
    int64_t compute_cap() const;
    void update_peak(int64_t other_bytes, double now_s);
    void decay_toward(int64_t target, int64_t other_bytes, double now_s);

    VramReserveConfig cfg_;
    int64_t total_vram_bytes_ = 0;
    int64_t observed_other_bytes_ = 0;
    int64_t peak_other_bytes_ = 0;
    int64_t effective_reserve_bytes_ = 0;
    int64_t calm_baseline_other_ = 0;
    double peak_at_s_ = 0.0;
    double calm_since_s_ = -1.0;
    double last_sample_s_ = 0.0;
    bool has_sample_ = false;
};

// One-shot startup helper: evaluates max(floor, margin(observed_other)) clamped to the config cap.
// Returns floor unchanged when unified == true, adaptive == false, or total_vram_bytes <= 0.
int64_t startup_vram_reserve_bytes(const VramReserveConfig& cfg, int64_t free_vram_bytes, int64_t tona_vram_bytes = 0);

}  // namespace tona::backend
