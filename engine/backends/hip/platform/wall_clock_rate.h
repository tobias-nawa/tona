// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The rate of wall_clock64 in kHz. Every time limit of the kernels (pass budget, yield, barrier and host waits, the
// grace before the driver watchdog) is counted in these ticks, so a wrong reported rate would move all of them.
// hipDeviceAttributeWallClockRate is what the driver reports; on the Radeon PRO V710 under Windows it matched the
// host clock (100005 kHz measured against 100000 reported), so this is a guard that changes nothing there
// (research/measurements/2026-12-22-windows-prefetch-copy.md).
#pragma once

#include <cmath>

namespace tona::gpu {

// The rate to use from the reported one and one measurement (device ticks per host millisecond, 0 = no measurement).
// The reported rate stays when the measurement agrees within `tolerance` (so Linux behaves as before) or is
// implausible (not finite, or off by more than a factor of `max_ratio` either way); otherwise the measured rate.
inline int choose_wall_khz(int reported_khz, double measured_khz, double tolerance = 0.05, double max_ratio = 5.0) {
    if (!std::isfinite(measured_khz) || measured_khz <= 0) return reported_khz;
    if (reported_khz <= 0) return 0;
    const double ratio = measured_khz / reported_khz;
    if (ratio > max_ratio || ratio < 1.0 / max_ratio) return reported_khz;
    if (std::fabs(ratio - 1.0) <= tolerance) return reported_khz;
    return static_cast<int>(std::lround(measured_khz));
}

// Device 0, measured once per process against the host's steady clock (a bounded kernel that runs 20 ms of the
// reported clock, at most 400 ms of host time); logs to stderr when it differs from the reported rate. Returns the
// reported rate when the measurement fails, 0 when the attribute is unavailable.
int wall_clock_khz();

}  // namespace tona::gpu
