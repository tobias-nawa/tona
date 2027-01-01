// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Diagnostic (TONA_ROUTE_WAIT=1): how long the host waits for the route event of a layer, the part of the layer the
// host cannot overlap. One line on stderr per 4000 layer plans.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "backends/cuda/offload/prefetch_gate.h"

namespace tona::cuda {

class RouteWait {
public:
    // Wraps the synchronization on the route event: `sync` is a callable
    template <class F>
    void measure(F&& sync) {
        if (!on_) return sync();
        const double t0 = steady_ms();
        sync();
        total_ms_ += steady_ms() - t0;
        if (++plans_ % 4000 == 0) {
            std::fprintf(stderr, "ROUTEWAIT %lld plans: %.1f us per plan\n", static_cast<long long>(plans_),
                         1000.0 * total_ms_ / static_cast<double>(plans_));
            total_ms_ = 0.0;
            plans_ = 0;
        }
    }

private:
    bool on_ = std::getenv("TONA_ROUTE_WAIT") != nullptr;
    double total_ms_ = 0.0;
    int64_t plans_ = 0;
};

}  // namespace tona::cuda
