// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// server/scheduler/turn_length.h: the turn is the shortest one that keeps the switch below its share of the time.
#include "server/scheduler/turn_length.h"
#include "testing/test_support.h"

namespace {

using namespace tona::server;
using tona::backend::Priority;

SwitchMeter measured(double park_s, double resume_s) {
    SwitchMeter m;
    m.observe_park(park_s);
    m.observe_resume(resume_s);
    return m;
}

void test_unmeasured_keeps_the_fixed_quantum() {
    const SwitchMeter none;
    EXPECT(turn_seconds(turn_policy(Priority::Work), none) == 2.0);
    EXPECT(turn_seconds(turn_policy(Priority::Balanced), none) == 5.0);
    EXPECT(turn_seconds(turn_policy(Priority::Tona), none) == 10.0);
}

void test_share_formula() {
    // Inkling 90K at 10 GB/s: 0.37 s out + 0.37 s in. Balanced allows 10%: 0.74 * 9 = 6.66 s
    const SwitchMeter slow = measured(0.37, 0.37);
    EXPECT(std::abs(turn_seconds(turn_policy(Priority::Balanced), slow) - 6.66) < 1e-9);
    // The switch cost stays at the share or below, for every priority
    for (Priority p : {Priority::Work, Priority::Balanced, Priority::Tona}) {
        const TurnPolicy pol = turn_policy(p);
        const double turn = turn_seconds(pol, slow);
        EXPECT(slow.switch_seconds() / (turn + slow.switch_seconds()) <= pol.share + 1e-9);
    }
    // A 5x faster switch: balanced turns of about a second, work shorter, tona longer; the old order stays
    const SwitchMeter fast = measured(0.037, 0.037);
    const double w = turn_seconds(turn_policy(Priority::Work), fast);
    const double b = turn_seconds(turn_policy(Priority::Balanced), fast);
    const double t = turn_seconds(turn_policy(Priority::Tona), fast);
    EXPECT(w < b && b < t);
    EXPECT(std::abs(b - 1.0) < 1e-9);  // the floor: 0.074 * 9 = 0.67 s is shorter
}

void test_floor_and_ceiling_and_order_for_every_switch_time() {
    for (double s : {0.0005, 0.01, 0.05, 0.2, 0.74, 3.0, 40.0}) {
        const SwitchMeter m = measured(s, s);
        const double w = turn_seconds(turn_policy(Priority::Work), m);
        const double b = turn_seconds(turn_policy(Priority::Balanced), m);
        const double t = turn_seconds(turn_policy(Priority::Tona), m);
        EXPECT(w <= b && b <= t);
        for (double x : {w, b, t}) EXPECT(x <= kTurnCeilingS);
        EXPECT(w >= turn_policy(Priority::Work).floor_s);
        EXPECT(t >= turn_policy(Priority::Tona).floor_s);
    }
}

void test_meter_follows_the_recent_switches() {
    SwitchMeter m;
    m.observe_park(0.4);
    EXPECT(m.switch_seconds() == 0.8);  // the resume not seen yet counts like the park
    m.observe_resume(0.2);
    EXPECT(std::abs(m.switch_seconds() - 0.6) < 1e-9);
    for (int i = 0; i < 12; i++) m.observe_park(0.05), m.observe_resume(0.05);  // the link got faster
    EXPECT(m.switch_seconds() < 0.11);
    m.observe_park(0.0);  // a failed or empty timing is ignored
    EXPECT(m.switch_seconds() < 0.11);
}

}  // namespace

int main() {
    test_unmeasured_keeps_the_fixed_quantum();
    test_share_formula();
    test_floor_and_ceiling_and_order_for_every_switch_time();
    test_meter_follows_the_recent_switches();
    return tona::test::finish("turn_length");
}
