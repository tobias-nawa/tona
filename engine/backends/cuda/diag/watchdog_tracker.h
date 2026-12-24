// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#pragma once

namespace tona::cuda {

inline constexpr double kStallWindowSec = 60.0;

// Track GPU timeout aborts: two timeouts within kStallWindowSec (60 s) signal fatal stall (EXIT_GPU_STALLED).
struct WatchdogTracker {
    bool has_prev = false;
    double prev_sec = 0.0;

    bool record_timeout(double now_sec) {
        if (has_prev && (now_sec - prev_sec) <= kStallWindowSec) return true;
        has_prev = true;
        prev_sec = now_sec;
        return false;
    }
};

}  // namespace tona::cuda
