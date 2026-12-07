// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// cpu/stall_guard.h: a stall needs several slow calls in a window, steal in it, and no major fault.
#include "cpu/stall_guard.h"
#include "testing/test_support.h"

using tona::cpu::Sample;
using tona::cpu::stall_confirmed;
using tona::cpu::StallWindow;
using tona::cpu::Window;

static void test_confirm() {
    // 26 CPUs, 250 ms window: 6500 CPU-ms; the floor 1 % is 65 ms = 7 ticks
    EXPECT(!stall_confirmed(Window{250, 0, 0}, 40, 26));      // no steal: bare metal, WSL2
    EXPECT(!stall_confirmed(Window{250, 6, 0}, 40, 26));      // 60 ms: under the floor
    EXPECT(stall_confirmed(Window{250, 8, 0}, 40, 26));       // 80 ms
    EXPECT(stall_confirmed(Window{250, 40, 0}, 40, 26));      // 4 to 6 % as measured with the stalls
    EXPECT(!stall_confirmed(Window{250, 40, 0}, 2, 26));      // two slow calls: an event, not a regime
    EXPECT(!stall_confirmed(Window{250, 0, 40000}, 40, 26));  // page faults without steal
    EXPECT(!stall_confirmed(Window{250, 40, 96}, 40, 26));    // steal and page faults: a page-fault stall
    EXPECT(!stall_confirmed(Window{250, -1, 0}, 40, 26));     // no /proc/stat
    EXPECT(!stall_confirmed(Window{0, 5, 0}, 40, 26));
}

// Drives StallWindow with a fake clock: calls of `ms` every `ms + 0.1` ms, steal growing by `steal_per_s` ticks
static bool run(double ms, int64_t steal_per_s, int64_t major_per_s, double seconds) {
    StallWindow w;
    double now = 0;
    bool hit = false;
    const auto read = [&] {
        return Sample{static_cast<int64_t>(now * steal_per_s / 1000), static_cast<int64_t>(now * major_per_s / 1000)};
    };
    while (now < seconds * 1000) {
        now += ms + 0.1;
        hit = w.observe(ms, now, read, 26) || hit;
    }
    return hit;
}

static void test_window() {
    EXPECT(run(12.0, 100, 0, 2.0));      // Bolt stall: 12 ms calls, 100 ticks/s = 1 CPU of 26 = 3.8 %
    EXPECT(!run(12.0, 0, 0, 2.0));       // slow calls without steal
    EXPECT(!run(12.0, 100, 5000, 2.0));  // slow calls, steal and page faults
    EXPECT(!run(0.3, 100, 0, 2.0));      // steal with normal calls: the switch would only cost speed
    EXPECT(!run(12.0, 100, 0, 0.2));     // not a full window yet
    StallWindow once;                    // one 14.6 ms call per start (thread team start), steal ticks around it
    double now = 0;
    bool hit = false;
    for (int i = 0; i < 4000; ++i) {
        now += 0.2;
        const double ms = i == 700 ? 14.6 : 0.2;
        hit = once.observe(ms, now, [&] { return Sample{i > 700 ? 2 : 0, 0}; }, 26) || hit;
    }
    EXPECT(!hit);
}

int main() {
    test_confirm();
    test_window();
    return tona::test::finish("stall_guard");
}
