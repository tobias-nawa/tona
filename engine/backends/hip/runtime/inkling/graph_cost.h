// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// TONA_DIAG: what capturing and instantiating one graph takes (time and device memory), so that the cost of one graph
// per region start is measured, not estimated.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>

#include "backends/hip/platform/vram_sysfs.h"
#include "base/env.h"

namespace tona::gpu::inkling {

class GraphCost {
public:
    GraphCost(const char* what, int64_t row0) : what_(what), row0_(row0), on_(env::flag("TONA_DIAG")) {
        if (on_) free0_ = free_bytes(), t0_ = std::chrono::steady_clock::now();
    }
    ~GraphCost() {
        if (!on_) return;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count();
        std::fprintf(stderr, "GRAPH %s region start %lld: capture and instantiate %.2f ms, device memory %+.2f MB\n",
                     what_, (long long)row0_, ms, ((double)free0_ - (double)free_bytes()) / 1048576.0);
    }
    GraphCost(const GraphCost&) = delete;
    GraphCost& operator=(const GraphCost&) = delete;

private:
    static size_t free_bytes() { return static_cast<size_t>(std::max<int64_t>(vram_free_sysfs(), 0)); }
    const char* what_;
    int64_t row0_;
    bool on_;
    size_t free0_ = 0;
    std::chrono::steady_clock::time_point t0_;
};

}  // namespace tona::gpu::inkling
