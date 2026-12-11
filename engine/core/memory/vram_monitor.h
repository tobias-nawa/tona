// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure-host dynamic VRAM pressure monitor for discrete GPU backends (issues #571, #812): tracks free VRAM via
// AdaptiveVramReserve while idle and raises a park request after sustained VRAM pressure (free < effective_reserve / 2
// for >= kVramPressureSustainSec), with recovery hysteresis at effective_reserve. Backends wrap this with their device
// memory query (e.g. cudaMemGetInfo in backends/cuda/vram_tick.h).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "core/memory/priority.h"
#include "core/memory/vram_reserve.h"

namespace tona::backend {

constexpr double kVramTickIntervalSec = 0.25;
constexpr double kVramPressureSustainSec = 5.0;

// Pure-host state machine for dynamic discrete-GPU VRAM monitoring and idle slot-park signaling.
class VramPressureMonitor {
public:
    VramPressureMonitor() = default;

    explicit VramPressureMonitor(const VramReserveConfig& cfg) : reserve_(cfg) {}

    static VramPressureMonitor from_device(size_t total_vram, int64_t default_reserve_mb, bool integrated,
                                           Priority prio = priority()) {
        VramReserveConfig cfg =
            VramReserveConfig::from_env(prio, static_cast<int64_t>(total_vram), integrated, default_reserve_mb);
        cfg.floor_bytes = std::max<int64_t>(128ll << 20, cfg.floor_bytes);
        return VramPressureMonitor(cfg);
    }

    bool enabled() const { return reserve_.adaptive(); }

    bool due(double now_s) const { return !has_poll_ || (now_s - last_poll_s_) >= kVramTickIntervalSec; }

    // Feed a new telemetry sample (bytes, monotonic seconds). Returns true while monitoring stays active.
    bool sample(size_t total_vram, size_t free_vram, size_t tona_vram, double now_s) {
        if (!enabled()) return false;
        has_poll_ = true;
        last_poll_s_ = now_s;
        const int64_t eff = reserve_.observe({static_cast<int64_t>(total_vram), static_cast<int64_t>(free_vram),
                                              static_cast<int64_t>(tona_vram), now_s});
        const int64_t free_b = static_cast<int64_t>(free_vram);
        const int64_t half_eff = eff / 2;
        if (free_b < half_eff) {
            if (low_since_s_ < 0.0) {
                low_since_s_ = now_s;
            } else if (!park_signaled_ && (now_s - low_since_s_) >= kVramPressureSustainSec) {
                park_request_ = true;
                park_signaled_ = true;
            }
        } else {
            low_since_s_ = -1.0;
            if (free_b >= eff) park_signaled_ = false;
        }
        return true;
    }

    bool take_park_request() { return std::exchange(park_request_, false); }
    bool park_pending() const { return park_request_; }
    VramReserveSnapshot snapshot() const { return reserve_.snapshot(); }

private:
    AdaptiveVramReserve reserve_;
    bool has_poll_ = false;
    double last_poll_s_ = 0.0;
    double low_since_s_ = -1.0;
    bool park_signaled_ = false;
    bool park_request_ = false;
};

}  // namespace tona::backend
