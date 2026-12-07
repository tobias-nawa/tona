// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The spin budget controller (cpu/wait_budget.h): exact steps with injected call statistics, no threads, no clock.
#include <cstdio>

#include "cpu/wait_budget.h"

namespace {
int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", what), fails++;
}
using tona::cpu::CallStats;
using tona::cpu::WaitController;
using tona::cpu::WaitParams;

constexpr CallStats kCalm{0, 40};
constexpr CallStats kPreempted{3, 40};
constexpr CallStats kSlowWake{0, 2000};

WaitParams small() {
    WaitParams p;
    p.calm_calls = 4;
    p.calm_calls_max = 16;
    p.probe_window = 3;
    p.climb_calls = 4;
    p.cap_us = 100;
    return p;
}

void calm(WaitController& c, int n) {
    for (int i = 0; i < n; i++) c.on_call(kCalm);
}

void test_climb_and_cap() {
    WaitController c(small());
    expect(c.budget_us() == 0, "starts parked");
    calm(c, 3);
    expect(c.budget_us() == 0, "3 calm calls: still parked");
    calm(c, 1);
    expect(c.budget_us() == 25, "4 calm calls: first step is 25 us, not a doubling from 0");
    calm(c, 4);
    expect(c.budget_us() == 50, "next step doubles");
    calm(c, 4);
    expect(c.budget_us() == 100, "doubles to the cap");
    calm(c, 8);
    expect(c.budget_us() == 100, "stays at the cap");
}

void test_halve_on_preemption() {
    WaitController c(small());
    calm(c, 12);
    expect(c.budget_us() == 100, "at the cap");
    c.on_call({1, 40});
    expect(c.budget_us() == 100, "one gap is below the limit");
    c.on_call(kPreempted);
    expect(c.budget_us() == 50, "halves at once");
    c.on_call(kPreempted);
    expect(c.budget_us() == 25, "halves again");
    c.on_call(kPreempted);
    expect(c.budget_us() == 0, "below the first step: parks");
}

void test_park_mode_needs_the_wake_signal() {
    WaitController c(small());
    calm(c, 1);  // the lowest wake-up latency seen: 40 us
    // under load in park mode the wake latency is high: calm never accumulates, the budget stays 0
    for (int i = 0; i < 100; i++) c.on_call({0, 300});
    expect(c.budget_us() == 0, "slow wakes (not calm, not loaded): no step up");
    for (int i = 0; i < 100; i++) c.on_call(kSlowWake);
    expect(c.budget_us() == 0, "very slow wakes: parked");
    calm(c, 3);
    expect(c.budget_us() == 0, "the count restarts after a slow wake");
    calm(c, 1);
    expect(c.budget_us() == 25, "calm wakes bring the probe");
}

void test_failed_probe_backs_off() {
    WaitController c(small());
    calm(c, 4);
    expect(c.budget_us() == 25, "probe");
    c.on_call(kPreempted);
    expect(c.budget_us() == 0, "the probe fails inside the window: parked");
    calm(c, 4);
    expect(c.budget_us() == 0, "the next probe waits twice as long (8 calls)");
    calm(c, 4);
    expect(c.budget_us() == 25, "second probe");
    c.on_call(kPreempted);
    calm(c, 15);
    expect(c.budget_us() == 0, "16 calls wait after the second failure");
    calm(c, 1);
    expect(c.budget_us() == 25, "third probe");
    c.on_call(kPreempted);
    calm(c, 16);
    expect(c.budget_us() == 25, "the wait stops growing at calm_calls_max");
}

void test_held_probe_resets_the_wait() {
    WaitController c(small());
    calm(c, 4);
    c.on_call(kPreempted);  // failed probe: need 8
    calm(c, 8);
    expect(c.budget_us() == 25, "probe");
    calm(c, 3);
    expect(c.budget_us() == 25, "inside the probe window and below climb_calls: still 25");
    calm(c, 1);
    expect(c.budget_us() == 50, "a held probe climbs after climb_calls (4) calm calls");
    c.on_call(kPreempted);
    c.on_call(kPreempted);
    expect(c.budget_us() == 0, "50, 25, then parked");
    calm(c, 4);
    expect(c.budget_us() == 25, "a held spin made the probes cheap again (4 calls)");
}

void test_slow_wake_in_spin_mode_is_load() {
    WaitController c(small());
    calm(c, 8);
    expect(c.budget_us() == 50, "50 us");
    c.on_call(kSlowWake);
    expect(c.budget_us() == 25, "a very slow wake halves the budget");
}
// A parked team of 26 threads wakes in about 250 us on a quiet host: the limits follow the lowest latency seen
void test_calm_scales_with_the_team() {
    WaitController c(small());
    for (int i = 0; i < 3; i++) c.on_call({0, 250});
    expect(c.budget_us() == 0, "3 calls");
    c.on_call({0, 250});
    expect(c.budget_us() == 25, "250 us wakes are calm once they are the lowest seen (4 calls)");
    WaitController d(small());
    for (int i = 0; i < 40; i++) d.on_call({0, 250});
    expect(d.budget_us() > 0, "the quiet host opens the pool");
    // load: the wake-up latency rises far above the lowest seen
    WaitController e(small());
    e.on_call({0, 250});
    for (int i = 0; i < 40; i++) e.on_call({0, 1800});
    expect(e.budget_us() == 0, "a latency 7 times the lowest keeps it parked");
}
void test_incall_spin_follows_calm() {
    WaitController c(small());
    expect(!c.calm_now(), "no spin before the first calm call");
    calm(c, 1);
    expect(c.calm_now(), "calm call: the barriers may spin");
    c.on_call({0, 300});
    expect(!c.calm_now(), "a slow wake: no spin at the barriers");
    c.on_call({0, 40});
    c.on_call(kPreempted);
    expect(!c.calm_now(), "load: no spin at the barriers");
}

void test_quicker_climb_after_a_held_probe() {
    WaitParams p = small();
    p.calm_calls = 8;
    p.climb_calls = 2;
    WaitController c(p);
    calm(c, 8);
    expect(c.budget_us() == 25, "the first probe needs 8 calm calls");
    calm(c, 3);
    expect(c.budget_us() == 50, "the third call is past the probe window and climbs after 2 calm calls");
}
}  // namespace

int main() {
    test_incall_spin_follows_calm();
    test_quicker_climb_after_a_held_probe();
    test_calm_scales_with_the_team();
    test_climb_and_cap();
    test_halve_on_preemption();
    test_park_mode_needs_the_wake_signal();
    test_failed_probe_backs_off();
    test_held_probe_resets_the_wait();
    test_slow_wake_in_spin_mode_is_load();
    if (fails == 0) std::puts("cpu_wait_budget: all passed");
    return fails == 0 ? 0 : 1;
}
