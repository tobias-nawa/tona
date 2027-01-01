// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Thin HIP wrapper over backend::VramPressureMonitor (core/memory/vram_monitor.h): polls vram_info_sysfs() while
// idle, updates KvPool reserve telemetry, and signals desktop VRAM parking. Stays free of <hip/hip_runtime.h> so
// pure-C++ translation units can include backend headers cleanly.
#pragma once

#include <chrono>
#include <cstddef>

#include "backends/hip/platform/vram_sysfs.h"
#include "core/memory/kv_pool.h"
#include "core/memory/priority.h"
#include "core/memory/vram_monitor.h"

namespace tona::gpu {

class HipVramTicker {
public:
    HipVramTicker() = default;

    void init(size_t total_vram, backend::Priority prio = backend::priority()) {
        monitor_ = backend::VramPressureMonitor::from_device(total_vram, -1, false, prio);
        t0_ = std::chrono::steady_clock::now();
        initialized_ = true;
    }

    // Call with stream_idle = (hipStreamQuery(st) == hipSuccess) so a live kernel is never blocked.
    bool tick(size_t tona_vram_bytes, bool stream_idle = true) {
        if (!initialized_ || !monitor_.enabled()) return false;
        const double now_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
        if (!monitor_.due(now_s)) return true;
        if (!stream_idle) return true;
        const VramSysfs vm = vram_info_sysfs();
        if (vm.total <= 0) return true;
        return monitor_.sample(static_cast<size_t>(vm.total), static_cast<size_t>(vm.free), tona_vram_bytes, now_s);
    }

    bool tick(size_t tona_vram_bytes, backend::KvPool& pool, bool stream_idle = true) {
        const bool active = tick(tona_vram_bytes, stream_idle);
        if (active) sync_reserve(pool);
        return active;
    }

    void sync_reserve(backend::KvPool& pool) const {
        const auto s = monitor_.snapshot();
        pool.set_vram_reserve_bytes(static_cast<size_t>(s.effective_reserve_bytes), static_cast<size_t>(s.floor_bytes),
                                    static_cast<size_t>(s.observed_other_bytes), s.adaptive);
    }

    bool take_park_request() { return monitor_.take_park_request(); }
    backend::VramReserveSnapshot snapshot() const { return monitor_.snapshot(); }

private:
    backend::VramPressureMonitor monitor_;
    std::chrono::steady_clock::time_point t0_{};
    bool initialized_ = false;
};

}  // namespace tona::gpu
