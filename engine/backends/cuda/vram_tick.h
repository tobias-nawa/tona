// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Dynamic desktop VRAM monitor for CUDA backends (issue #571): tracks free VRAM via AdaptiveVramReserve while idle
// and raises a park request after sustained desktop VRAM pressure (free < effective_reserve / 2 for >= 5 s), with
// recovery hysteresis at effective_reserve. Pure host logic lives in CudaVramMonitor so unit tests cover it without
// CUDA; CudaVramTicker adds the thin cudaMemGetInfo + steady_clock wrapper for .cu backends.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "backends/cuda/plan.h"
#include "core/memory/priority.h"
#include "core/memory/vram_reserve.h"

#if defined(__CUDACC__) || defined(TONA_HAVE_CUDA)
#include "backends/cuda/device.h"
#endif

namespace tona::cuda {

constexpr double kVramTickIntervalSec = 0.25;
constexpr double kVramPressureSustainSec = 5.0;

// Pure-host state machine for dynamic CUDA VRAM monitoring and idle slot-park signaling.
class CudaVramMonitor {
public:
    CudaVramMonitor() = default;

    explicit CudaVramMonitor(const backend::VramReserveConfig& cfg) : reserve_(cfg) {}

    static CudaVramMonitor from_device(size_t total_vram, bool has_watchdog, bool integrated,
                                       backend::Priority prio = backend::priority()) {
        const int64_t def_mb = cuda_default_reserve_mb(has_watchdog);
        backend::VramReserveConfig cfg =
            backend::VramReserveConfig::from_env(prio, static_cast<int64_t>(total_vram), integrated, def_mb);
        cfg.floor_bytes = std::max<int64_t>(128ll << 20, cfg.floor_bytes);
        return CudaVramMonitor(cfg);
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
    backend::VramReserveSnapshot snapshot() const { return reserve_.snapshot(); }

private:
    backend::AdaptiveVramReserve reserve_;
    bool has_poll_ = false;
    double last_poll_s_ = 0.0;
    double low_since_s_ = -1.0;
    bool park_signaled_ = false;
    bool park_request_ = false;
};

#if defined(__CUDACC__) || defined(TONA_HAVE_CUDA)
// Thin CUDA runtime wrapper polling cudaMemGetInfo when idle (never blocks an active stream).
class CudaVramTicker {
public:
    CudaVramTicker() = default;

    void init(const DeviceInfo& dev) {
        monitor_ = CudaVramMonitor::from_device(dev.total_vram, dev.has_watchdog, dev.integrated);
        t0_ = std::chrono::steady_clock::now();
        initialized_ = true;
    }

    bool tick(size_t tona_vram_bytes, cudaStream_t stream = nullptr) {
        if (!initialized_ || !monitor_.enabled()) return false;
        const double now_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
        if (!monitor_.due(now_s)) return true;
        if (stream != nullptr && cudaStreamQuery(stream) != cudaSuccess) return true;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return true;
        return monitor_.sample(total_b, free_b, tona_vram_bytes, now_s);
    }

    bool take_park_request() { return monitor_.take_park_request(); }
    backend::VramReserveSnapshot snapshot() const { return monitor_.snapshot(); }

private:
    CudaVramMonitor monitor_;
    std::chrono::steady_clock::time_point t0_{};
    bool initialized_ = false;
};
#endif

}  // namespace tona::cuda
