// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Thin CUDA wrapper over backend::VramPressureMonitor (core/memory/vram_monitor.h): binds cuda_default_reserve_mb()
// and polls cudaMemGetInfo when idle without blocking an active stream.
#pragma once

#include <chrono>
#include <cstddef>

#include "backends/cuda/plan.h"
#include "core/memory/kv_pool.h"
#include "core/memory/priority.h"
#include "core/memory/vram_monitor.h"

#if defined(__CUDACC__) || defined(TONA_CUDA_BACKEND_TU)
#include "backends/cuda/device.h"
#endif

namespace tona::cuda {

inline backend::VramPressureMonitor make_cuda_vram_monitor(size_t total_vram, bool has_watchdog, bool integrated,
                                                           backend::Priority prio = backend::priority()) {
    return backend::VramPressureMonitor::from_device(total_vram, cuda_default_reserve_mb(has_watchdog), integrated,
                                                     prio);
}

#if defined(__CUDACC__) || defined(TONA_CUDA_BACKEND_TU)
// Thin CUDA runtime wrapper polling cudaMemGetInfo when idle (never blocks an active stream).
class CudaVramTicker {
public:
    CudaVramTicker() = default;

    void init(const DeviceInfo& dev) {
        monitor_ = make_cuda_vram_monitor(dev.total_vram, dev.has_watchdog, dev.integrated);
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

    bool tick_pool(size_t tona_vram_bytes, backend::KvPool& pool, cudaStream_t stream = nullptr) {
        const bool active = tick(tona_vram_bytes, stream);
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
#endif

}  // namespace tona::cuda
