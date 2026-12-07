// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The team pool (cpu/team_pool.h): coverage of the work-sharing loops, many barriers and runs, a change of the team
// size. Real threads, wide bounds, no timing assertions.
#include <atomic>
#include <cstdio>
#include <vector>

#include "cpu/team_pool.h"

namespace {
int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", what), fails++;
}
using tona::cpu::Team;
using tona::cpu::TeamPool;

void test_loops(int n) {
    constexpr int64_t kN = 1000;
    std::vector<std::atomic<int>> hit(kN), hit2(kN);
    for (auto& h : hit) h = 0;
    for (auto& h : hit2) h = 0;
    int64_t sum = 0;
    TeamPool::instance().run(n, [&](Team& t) {
        t.dynamic(kN, 3, [&](int64_t k) { hit[static_cast<size_t>(k)]++; });
        // after the barrier of the loop every iteration is done
        int64_t seen = 0;
        for (auto& h : hit) seen += h.load();
        if (t.tid() == 0) sum = seen;
        t.barrier();
        t.blocks(kN, [&](int64_t k) { hit2[static_cast<size_t>(k)]++; });
    });
    bool once = true;
    for (int64_t k = 0; k < kN; k++)
        once = once && hit[static_cast<size_t>(k)] == 1 && hit2[static_cast<size_t>(k)] == 1;
    expect(once, "every iteration of both loops ran exactly once");
    expect(sum == kN, "the barrier after a loop publishes all its work");
}

void test_many_runs() {
    std::atomic<int64_t> total{0};
    for (int r = 0; r < 3000; r++)
        TeamPool::instance().run(4, [&](Team& t) {
            for (int b = 0; b < 4; b++) {
                total.fetch_add(1, std::memory_order_relaxed);
                t.barrier();
            }
        });
    expect(total.load() == 3000LL * 4 * 4, "3000 runs of 4 barriers on 4 threads");
}
void test_force() {
    using Mode = TeamPool::WaitMode;
    TeamPool& p = TeamPool::instance();
    p.force_mode(Mode::Spin);
    expect(p.spinning() && p.budget_us() > 0, "forced spin: spinning at once");
    for (int r = 0; r < 50; r++) p.run(3, [](Team& t) { t.barrier(); });
    expect(p.spinning(), "the controller leaves a forced budget alone");
    p.force_mode(Mode::Passive);
    expect(!p.spinning() && p.budget_us() == 0, "forced passive: parked at once");
    for (int r = 0; r < 600; r++) p.run(3, [](Team& t) { t.barrier(); });
    expect(!p.spinning(), "frozen in passive");
    p.force_mode(Mode::Adaptive);
    expect(!p.spinning(), "adaptive restarts parked");
}
}  // namespace

int main() {
    test_force();
    for (int n : {1, 2, 4, 3, 8, 2}) test_loops(n);
    test_many_runs();
    if (fails == 0) std::puts("cpu_team_pool: all passed");
    return fails == 0 ? 0 : 1;
}
