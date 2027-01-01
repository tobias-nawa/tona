// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The rule that picks the wall clock rate: a measurement that agrees keeps the reported rate, a clearly different
// plausible one wins, an implausible one is ignored.
#include <cmath>
#include <limits>

#include "backends/hip/platform/wall_clock_rate.h"
#include "testing/test_support.h"

namespace {

using tona::gpu::choose_wall_khz;

void test_agreement_keeps_the_reported_rate() {
    EXPECT(choose_wall_khz(100000, 100000.0) == 100000);
    EXPECT(choose_wall_khz(100000, 103000.0) == 100000);
    EXPECT(choose_wall_khz(100000, 96000.0) == 100000);
}

void test_half_rate_uses_the_measurement() {
    EXPECT(choose_wall_khz(100000, 50000.0) == 50000);
    EXPECT(choose_wall_khz(100000, 49412.6) == 49413);
    EXPECT(choose_wall_khz(100000, 200000.0) == 200000);
    // Pass budget 1500 ms + grace 300 ms: the ticks of the wrong rate end at 3.6 s, those of the measured rate at 1.8 s
    const int khz = choose_wall_khz(100000, 50000.0);
    EXPECT(std::lround(1800.0 * khz / 50000.0) == 1800);
    EXPECT(std::lround(1800.0 * 100000 / 50000.0) == 3600);
}

void test_implausible_measurements_are_ignored() {
    EXPECT(choose_wall_khz(100000, 0.0) == 100000);
    EXPECT(choose_wall_khz(100000, -5.0) == 100000);
    EXPECT(choose_wall_khz(100000, std::numeric_limits<double>::quiet_NaN()) == 100000);
    EXPECT(choose_wall_khz(100000, std::numeric_limits<double>::infinity()) == 100000);
    EXPECT(choose_wall_khz(100000, 10000.0) == 100000);   // 10 times slower: not credible
    EXPECT(choose_wall_khz(100000, 900000.0) == 100000);  // 9 times faster
    EXPECT(choose_wall_khz(100000, 21000.0) == 21000);    // factor 4.76 is inside the limit
}

void test_no_reported_rate() {
    EXPECT(choose_wall_khz(0, 50000.0) == 0);
    EXPECT(choose_wall_khz(-1, 50000.0) == 0);
}

}  // namespace

int main() {
    return tona::test::run("wall_clock_rate", [] {
        test_agreement_keeps_the_reported_rate();
        test_half_rate_uses_the_measurement();
        test_implausible_measurements_are_ignored();
        test_no_reported_rate();
    });
}
