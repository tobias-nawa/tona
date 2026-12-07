// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Straggler detection (cpu/straggler.h) with injected arrival times. No hardware needed.
#include <algorithm>
#include <cstdint>
#include <vector>

#include "cpu/straggler.h"
#include "testing/test_support.h"

namespace {

using tona::cpu::StragglerDetector;
using tona::cpu::StragglerParams;

// Arrival times for n members: 10 us apart; member `late` (if >= 0) arrives lag_ns behind the median
void make_arrivals(std::vector<int64_t>& a, int n, int late, int64_t lag_ns, int64_t base) {
    a.assign(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) a[static_cast<size_t>(i)] = base + static_cast<int64_t>(i) * 10'000;
    if (late >= 0) a[static_cast<size_t>(late)] = base + static_cast<int64_t>(n) * 10'000 / 2 + lag_ns;
}

void test_calm_and_single_straggler() {
    constexpr int n = 8;
    StragglerParams p;
    std::vector<bool> active(n, true);
    std::vector<int64_t> a;

    // Calm calls never exclude
    {
        StragglerDetector d(n, p);
        int got = -1;
        for (int i = 0; i < 500; ++i) {
            make_arrivals(a, n, -1, 0, i * 1'000'000LL);
            got = std::max(got, d.on_call(a.data(), active));
        }
        EXPECT(got == -1);
    }

    // Member 5 is 300 us late in every call: excluded after one window
    {
        StragglerDetector d(n, p);
        int got = -1;
        for (int i = 0; i < 64 && got < 0; ++i) {
            make_arrivals(a, n, 5, 300'000, i * 1'000'000LL);
            got = d.on_call(a.data(), active);
        }
        EXPECT(got == 5);
    }

    // Late calls spread across many members: nobody dominates same_share
    {
        StragglerDetector d(n, p);
        int got = -1;
        for (int i = 0; i < 640; ++i) {
            make_arrivals(a, n, 1 + i % 6, 300'000, i * 1'000'000LL);
            got = std::max(got, d.on_call(a.data(), active));
        }
        EXPECT(got == -1);
    }

    // Late in 1 of 4 calls: below confirm count
    {
        StragglerDetector d(n, p);
        int got = -1;
        for (int i = 0; i < 640; ++i) {
            make_arrivals(a, n, i % 4 == 0 ? 5 : -1, 300'000, i * 1'000'000LL);
            got = std::max(got, d.on_call(a.data(), active));
        }
        EXPECT(got == -1);
    }
}

void test_guards_and_reprobe() {
    constexpr int n = 8;
    StragglerParams p;
    std::vector<bool> active(n, true);
    std::vector<int64_t> a;

    // Never shrink below min_team
    {
        StragglerParams q = p;
        q.min_team = 8;
        StragglerDetector d(n, q);
        int got = -1;
        for (int i = 0; i < 200; ++i) {
            make_arrivals(a, n, 5, 300'000, i * 1'000'000LL);
            got = std::max(got, d.on_call(a.data(), active));
        }
        EXPECT(got == -1);
    }

    // Member 0 (the caller) is never excluded
    {
        StragglerDetector d(n, p);
        for (int i = 0; i < 64; ++i) {
            make_arrivals(a, n, 0, 300'000, i * 1'000'000LL);
            EXPECT(d.on_call(a.data(), active) != 0);
        }
    }

    // Fewer than 2 active members returns -1 safely
    {
        StragglerDetector d(n, p);
        std::vector<bool> one_active(n, false);
        one_active[0] = true;
        make_arrivals(a, n, -1, 0, 0);
        EXPECT(d.on_call(a.data(), one_active) == -1);
    }

    // Excluded members rejoin after reprobe_calls
    {
        StragglerParams q = p;
        q.reprobe_calls = 100;
        StragglerDetector d(n, q);
        EXPECT(!d.reprobe());
        int got = -1;
        for (int i = 0; i < 64 && got < 0; ++i) {
            make_arrivals(a, n, 5, 300'000, i * 1'000'000LL);
            got = d.on_call(a.data(), active);
        }
        active[5] = false;
        bool reprobed = false;
        for (int i = 0; i < 150; ++i) {
            make_arrivals(a, n, -1, 0, (100 + i) * 1'000'000LL);
            d.on_call(a.data(), active);
            reprobed = reprobed || d.reprobe();
        }
        EXPECT(got == 5 && reprobed);
        EXPECT(!d.reprobe());
    }
}

}  // namespace

int main() {
    return tona::test::run("cpu_straggler", [] {
        test_calm_and_single_straggler();
        test_guards_and_reprobe();
    });
}
