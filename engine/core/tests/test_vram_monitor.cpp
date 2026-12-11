// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for core/memory/vram_monitor.h (backend::VramPressureMonitor): disabled modes, poll cadence,
// transient vs sustained pressure timer, edge-triggered hysteresis, and recovery re-arming.
#include <cstddef>

#include "core/memory/vram_monitor.h"
#include "testing/test_support.h"

namespace {

using tona::backend::Priority;
using tona::backend::VramPressureMonitor;

constexpr size_t MiB = 1ull << 20;
constexpr size_t GiB = 1ull << 30;

void clear_vram_env() {
    tona::test::unset_env("TONA_VRAM_RESERVE_MB");
    tona::test::unset_env("TONA_VRAM_RESERVE_ADAPTIVE");
    tona::test::unset_env("TONA_DETERMINISTIC");
}

void test_disabled_modes() {
    clear_vram_env();

    // Integrated UMA disables dynamic VRAM monitoring.
    VramPressureMonitor uma = VramPressureMonitor::from_device(128 * GiB, 1024, true, Priority::Balanced);
    EXPECT(!uma.enabled());
    EXPECT(!uma.sample(128 * GiB, 2 * GiB, 60 * GiB, 10.0));
    EXPECT(!uma.take_park_request());

    // Deterministic mode disables dynamic VRAM monitoring.
    tona::test::set_env("TONA_DETERMINISTIC", "1");
    VramPressureMonitor det = VramPressureMonitor::from_device(16 * GiB, 1024, false, Priority::Balanced);
    EXPECT(!det.enabled());
    tona::test::unset_env("TONA_DETERMINISTIC");

    // Explicit adaptive=0 disables monitoring.
    tona::test::set_env("TONA_VRAM_RESERVE_ADAPTIVE", "0");
    VramPressureMonitor off = VramPressureMonitor::from_device(16 * GiB, 1024, false, Priority::Work);
    EXPECT(!off.enabled());
    clear_vram_env();
}

void test_floor_and_cadence() {
    clear_vram_env();
    // Small default reserve clamps floor_bytes to at least 128 MiB.
    VramPressureMonitor mon = VramPressureMonitor::from_device(8 * GiB, 16, false, Priority::Tona);
    EXPECT(mon.enabled());
    EXPECT(mon.snapshot().floor_bytes >= static_cast<int64_t>(128 * MiB));
    EXPECT(mon.due(0.0));
    EXPECT(mon.sample(8 * GiB, 2 * GiB, 5 * GiB, 1.0));
    EXPECT(!mon.due(1.1));
    EXPECT(!mon.due(1.24));
    EXPECT(mon.due(1.25));
}

void test_sustain_timer_hysteresis_and_recovery() {
    clear_vram_env();
    VramPressureMonitor mon = VramPressureMonitor::from_device(16 * GiB, 1024, false, Priority::Work);
    EXPECT(mon.enabled());

    // Quiet baseline.
    EXPECT(mon.sample(16 * GiB, 3 * GiB, 12 * GiB, 0.0));
    EXPECT(!mon.park_pending() && !mon.take_park_request());

    // Brief spike (< 5 s): does not signal park and resets timer upon recovery.
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 1.0));
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 4.9));
    EXPECT(!mon.park_pending() && !mon.take_park_request());
    EXPECT(mon.sample(16 * GiB, 4 * GiB, 12 * GiB, 5.0));
    EXPECT(!mon.take_park_request());

    // Sustained pressure (>= 5 s below eff / 2): fires once and clears on take_park_request().
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 10.0));
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 14.75));
    EXPECT(!mon.take_park_request());
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 15.0));
    EXPECT(mon.park_pending());
    EXPECT(mon.take_park_request());
    EXPECT(!mon.park_pending() && !mon.take_park_request());

    // Inside hysteresis band [eff / 2, eff): does not re-arm for another spike.
    const size_t eff = static_cast<size_t>(mon.snapshot().effective_reserve_bytes);
    EXPECT(eff > 2 * GiB);
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 21.0));
    EXPECT(!mon.take_park_request());
    EXPECT(mon.sample(16 * GiB, eff / 2 + 64 * MiB, 12 * GiB, 22.0));
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 28.0));
    EXPECT(!mon.take_park_request());

    // Full recovery (free >= eff) re-arms for a future sustained spike.
    EXPECT(mon.sample(16 * GiB, eff + 256 * MiB, 12 * GiB, 30.0));
    EXPECT(mon.sample(16 * GiB, 300 * MiB, 12 * GiB, 31.0));
    EXPECT(mon.sample(16 * GiB, 300 * MiB, 12 * GiB, 36.0));
    EXPECT(mon.take_park_request());
}

}  // namespace

int main() {
    return tona::test::run("vram_monitor", [] {
        test_disabled_modes();
        test_floor_and_cadence();
        test_sustain_timer_hysteresis_and_recovery();
    });
}
