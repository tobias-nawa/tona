// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Replay of the Metal arena cache after its victim rule moved to core/experts/stamp_lru.h: random slot states go to
// the loop as it was before (the oracle below) and to ArenaLru::stage_slot, the chosen slot must be equal.
#include <cstdint>
#include <random>
#include <vector>

#include "backends/metal/arena_txn.h"
#include "testing/test_support.h"

namespace {

// The victim loop of metal/arena_txn.h before the shared rule
int old_metal_victim(const std::vector<int>& cexp, const std::vector<uint64_t>& ctick, int lru, uint64_t tick) {
    int v = -1;
    for (int k = 0; k < lru; k++)
        if (cexp[k] != -2 && ctick[k] < tick && (v < 0 || ctick[k] < ctick[v])) v = k;
    return v;
}

void test_metal_arena_replay() {
    std::mt19937 rng(11);
    for (int round = 0; round < 200; ++round) {
        const int lru = 1 + static_cast<int>(rng() % 9);
        tona::metal::ArenaLru a;
        a.reset(1, 16, lru);
        const uint64_t tick = 1 + rng() % 12;
        for (int k = 0; k < lru; ++k) {
            a.cexp[k] = static_cast<int>(rng() % 3) - 2;  // -2 freed, -1 free, 0 used
            if (a.cexp[k] == 0) a.cexp[k] = static_cast<int>(rng() % 16);
            a.ctick[k] = rng() % 14;
        }
        const int want = old_metal_victim(a.cexp, a.ctick, lru, tick);
        int evicted = -1;
        uint64_t at = 0;
        EXPECT(a.stage_slot(0, tick, &evicted, &at) == want);
    }
}

}  // namespace

int main() {
    return tona::test::run("test_metal_arena_lru", [] { test_metal_arena_replay(); });
}
