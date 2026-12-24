// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// server/LoopGuard on scripted token streams: a true loop reaches the bound, wanted periodic runs up to the bound stay
// below it, and the cost of the check per token
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include "server/signals/loop_guard.h"
#include "testing/sanitizer.h"
#include "testing/test_support.h"

using tona::server::longest_periodic_span;
using tona::server::LoopConfig;
using tona::server::LoopGuard;

namespace {

std::vector<int32_t> noise(std::mt19937& rng, int n, int vocab = 5000) {
    std::vector<int32_t> v;
    v.reserve((size_t)n);
    for (int i = 0; i < n; i++) v.push_back((int32_t)(rng() % vocab));
    return v;
}

void append(std::vector<int32_t>& a, const std::vector<int32_t>& b, int times = 1) {
    for (int i = 0; i < times; i++) a.insert(a.end(), b.begin(), b.end());
}

struct Verdict {
    int fed = 0;     // tokens fed until the first token at the bound (all of them without one)
    int period = 0;  // unit of the run that reached it
    bool hit = false;
};

Verdict run(const std::vector<int32_t>& s, const LoopConfig& c = {}) {
    LoopGuard g(c);
    Verdict v;
    for (const int32_t t : s) {
        const LoopGuard::Step st = g.feed(t);
        v.fed++;
        if (st.span >= c.min_span) {
            v.hit = true, v.period = st.period;
            return v;
        }
    }
    return v;
}

// A unit repeated until the end: found where the run reaches the bound, with the smallest unit that repeats
int check_loop() {
    std::mt19937 rng(1);
    const LoopConfig c;
    int fail = 0;
    for (const int period : {1, 3, 20, 120, 250}) {
        std::vector<int32_t> s = noise(rng, 80), unit = noise(rng, period);
        append(s, unit, (c.min_span + 2 * period) / period + 1);
        const Verdict v = run(s);
        // the run starts where the unit starts: 80 tokens of text, then min_span tokens of it
        if (!v.hit || v.period != period || v.fed != 80 + c.min_span)
            fail++, std::fprintf(stderr, "period %d: hit %d unit %d after %d tokens\n", period, v.hit, v.period, v.fed);
    }
    std::printf("loops: %d failures\n", fail);
    return fail;
}

// Wanted repetition up to the bound does not end the reply: 20 runs of different units, each just below the bound
int check_wanted() {
    std::mt19937 rng(2);
    const LoopConfig c;
    int fail = 0;
    for (int i = 0; i < 20; i++) {
        const int period = 1 + (int)(rng() % 64);
        std::vector<int32_t> s = noise(rng, 50), unit = noise(rng, period);
        append(s, unit, (c.min_span - period - 1) / period + 1);  // a run that stays below min_span
        s.resize(50 + (size_t)c.min_span - 1);
        append(s, noise(rng, 100));
        if (run(s).hit) fail++, std::fprintf(stderr, "wanted run %d (unit %d) ended\n", i, period);
    }
    // an array of 100 zeros, a table of equal rows, a hex dump: periodic, short, wanted
    std::vector<int32_t> s = noise(rng, 30);
    append(s, {48, 44}, 100), append(s, noise(rng, 30)), append(s, noise(rng, 7), 40), append(s, noise(rng, 30));
    if (run(s).hit) fail++, std::fprintf(stderr, "array or table ended\n");
    std::printf("wanted repetition: %d failures\n", fail);
    return fail;
}

// A run that the request holds: the longest run of the unit in the request is what the caller adds to the bound
int check_longest_span() {
    std::mt19937 rng(3);
    std::vector<int32_t> s = noise(rng, 40);
    append(s, {7, 8, 9}, 50), append(s, noise(rng, 40)), append(s, {7, 8, 9}, 10);
    int fail = longest_periodic_span(s.data(), s.size(), 3) == 150 ? 0 : 1;
    fail += longest_periodic_span(s.data(), s.size(), 4) == 0 ? 0 : 1;
    std::printf("longest span in a request: %d failures\n", fail);
    return fail;
}

// What the check costs for one token, so that no card is needed to know it does not slow decode
int check_cost() {
    std::mt19937 rng(4);
    const std::vector<int32_t> s = noise(rng, 200000, 100000);
    LoopGuard g;
    const auto t0 = std::chrono::steady_clock::now();
    int sink = 0;
    for (const int32_t t : s) sink += g.feed(t).span;
    const double ns =
        std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / (double)s.size();
    std::printf("cost per token: %.0f ns (sink %d)\n", ns, sink);
    // decode takes 5 ms or more per token: 20 us is 0.4%
    return !tona::test::kOptimizedBuild || ns < 20000 * tona::test::kTimeFactor ? 0 : 1;
}

}  // namespace

int main() {
    return tona::test::guard(
        "loop_guard", [] { return check_loop() + check_wanted() + check_longest_span() + check_cost() ? 1 : 0; });
}
