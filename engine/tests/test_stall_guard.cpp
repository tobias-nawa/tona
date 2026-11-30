// cpu/stall_guard.h: a stall needs a slow call and steal; neither alone, and never before the warm-up.
#include "cpu/stall_guard.h"
#include "tests/test_support.h"

using tona::cpu::StallDetector;

static void warm(StallDetector& d, double ms) {
    for (int i = 0; i < StallDetector::kWarmup; ++i) EXPECT(!d.candidate(ms));
}

static void test_detector() {
    StallDetector d;
    warm(d, 0.3);
    EXPECT(!d.candidate(0.9));  // 3x: normal spread
    EXPECT(!d.candidate(0.35));
    EXPECT(d.candidate(12.0));  // 40x the median and above the floor
    StallDetector e;
    warm(e, 0.05);
    EXPECT(!e.candidate(4.0));  // 80x the median but under the floor: noise
    StallDetector c;
    EXPECT(!c.candidate(50.0));  // no median yet
    for (int i = 0; i < 10; ++i) EXPECT(!c.candidate(0.3));
    EXPECT(!c.candidate(50.0));  // still in the warm-up
}

static void test_confirm() {
    using tona::cpu::stall_confirmed;
    int64_t seen = 100;
    EXPECT(!stall_confirmed(true, 100, seen));   // bare metal, WSL2: no steal ticks, no switch
    EXPECT(!stall_confirmed(false, 120, seen));  // steal without a slow call
    EXPECT(seen == 100);
    EXPECT(!stall_confirmed(true, -1, seen));  // no /proc/stat
    EXPECT(stall_confirmed(true, 105, seen) && seen == 105);
    EXPECT(!stall_confirmed(true, 105, seen));  // the same steal does not count twice
}

int main() {
    test_detector();
    test_confirm();
    return tona::test::finish("stall_guard");
}
