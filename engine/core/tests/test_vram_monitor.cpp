// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for core/memory/vram_monitor.h (backend::VramPressureMonitor): disabled modes, poll cadence,
// transient vs sustained pressure timer, edge-triggered hysteresis, and recovery re-arming.
#include <cstddef>

#include "core/memory/vram_monitor.h"
#include "core/memory/vram_reserve.h"
#include "testing/test_support.h"

namespace {

using tona::backend::Priority;
using tona::backend::startup_vram_reserve_bytes;
using tona::backend::VramPressureMonitor;
using tona::backend::VramReserveConfig;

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

    // The reserve is the rule's own value (max of the floor and the margin on the others' use), asked from the
    // function the engine start uses with the same inputs: no second formula here
    const VramReserveConfig cfg =
        VramReserveConfig::from_env(Priority::Work, static_cast<int64_t>(16 * GiB), false, 1024);
    const auto eff_at = [&](size_t free) {
        return static_cast<size_t>(
            startup_vram_reserve_bytes(cfg, static_cast<int64_t>(free), static_cast<int64_t>(12 * GiB)));
    };
    const size_t eff = static_cast<size_t>(mon.snapshot().effective_reserve_bytes);
    EXPECT(eff == eff_at(400 * MiB));
    // The sustained-pressure samples above (400 MiB) lie below half of it, and the borders keep the same reserve
    EXPECT(400 * MiB < eff / 2);
    EXPECT(eff_at(eff / 2 - 1) == eff && eff_at(eff / 2) == eff && eff_at(eff - 1) == eff && eff_at(eff) == eff);

    // Inside hysteresis band [eff / 2, eff): does not re-arm for another spike.
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 21.0));
    EXPECT(!mon.take_park_request());
    EXPECT(mon.sample(16 * GiB, eff / 2 + 64 * MiB, 12 * GiB, 22.0));
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 28.0));
    EXPECT(!mon.take_park_request());
    EXPECT(mon.sample(16 * GiB, eff - 1, 12 * GiB, 29.0));  // one byte under eff: still inside the band
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 30.0));
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 36.0));
    EXPECT(!mon.take_park_request());

    // Full recovery (free >= eff) re-arms for a future sustained spike.
    EXPECT(mon.sample(16 * GiB, eff, 12 * GiB, 40.0));  // exactly eff
    EXPECT(mon.sample(16 * GiB, 300 * MiB, 12 * GiB, 41.0));
    EXPECT(mon.sample(16 * GiB, 300 * MiB, 12 * GiB, 46.0));
    EXPECT(mon.take_park_request());
}

// The border of the pressure itself: exactly eff / 2 free is not below it, one byte less is
void test_pressure_border() {
    clear_vram_env();
    VramPressureMonitor mon = VramPressureMonitor::from_device(16 * GiB, 1024, false, Priority::Work);
    EXPECT(mon.sample(16 * GiB, 3 * GiB, 12 * GiB, 0.0));
    const size_t half = static_cast<size_t>(mon.snapshot().effective_reserve_bytes) / 2;
    EXPECT(mon.sample(16 * GiB, half, 12 * GiB, 1.0));  // at eff / 2: not under
    EXPECT(mon.sample(16 * GiB, half, 12 * GiB, 10.0));
    EXPECT(!mon.take_park_request());
    EXPECT(mon.sample(16 * GiB, half - 1, 12 * GiB, 11.0));  // one byte under: the timer starts
    EXPECT(mon.sample(16 * GiB, half - 1, 12 * GiB, 15.9));
    EXPECT(!mon.take_park_request());
    EXPECT(mon.sample(16 * GiB, half - 1, 12 * GiB, 16.0));  // 5 s under
    EXPECT(mon.take_park_request());
}

}  // namespace

int main() {
    return tona::test::run("vram_monitor", [] {
        test_disabled_modes();
        test_floor_and_cadence();
        test_sustain_timer_hysteresis_and_recovery();
        test_pressure_border();
    });
}
