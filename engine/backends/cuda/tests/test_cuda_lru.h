// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for LruCache victim selection with reserved slots (empty-slot fill collision fix).
#pragma once

#include <cstdint>
#include <vector>

#include "backends/cuda/lru_cache.h"
#include "core/experts/slot_seed.h"
#include "testing/test_support.h"

namespace tona::cuda::test_lru {

inline void test_empty_slot_fill_selection() {
    LruCache c(16, 4);
    c.invalidate_all();
    EXPECT(c.has_empty());

    std::vector<uint8_t> pinned(16, 0);
    std::vector<uint8_t> taken(static_cast<size_t>(c.n_slots()), 0);
    std::vector<int> chosen;
    for (int i = 0; i < 4; ++i) {
        const int v = c.pick_victim(pinned, &taken);
        EXPECT(v >= 0);
        taken[v] = 1;
        const int old_e = c.slot_expert(v);
        if (old_e >= 0) pinned[old_e] = 1;
        chosen.push_back(v);
    }
    EXPECT(chosen == (std::vector<int>{0, 1, 2, 3}));
    EXPECT(c.pick_victim(pinned, &taken) == -1);
}

inline void test_mixed_empty_and_occupied_fill_selection() {
    LruCache c(16, 4);
    c.invalidate_all();
    c.install(1, 5);
    c.install(3, 7);

    std::vector<uint8_t> pinned(16, 0);
    pinned[5] = 1;  // slot 1 pinned; slots 0 and 2 empty (stamp 0), slot 3 occupied unpinned (stamp 2)
    std::vector<uint8_t> taken(static_cast<size_t>(c.n_slots()), 0);
    std::vector<int> chosen;
    for (int i = 0; i < 4; ++i) {
        const int v = c.pick_victim(pinned, &taken);
        if (v < 0) break;
        taken[v] = 1;
        const int old_e = c.slot_expert(v);
        if (old_e >= 0) pinned[old_e] = 1;
        chosen.push_back(v);
    }
    EXPECT(chosen == (std::vector<int>{0, 2, 3}));
}

inline void test_deferred_install_and_recover_reset() {
    LruCache c(16, 4);  // slots 0..3 initially hold experts 0..3
    std::vector<uint8_t> pinned(16, 0);
    pinned[0] = 1;  // expert 0 is a hit in slot 0

    // Plan two fills without calling install() yet (matching plan_layer before schedule_fills H2D copies).
    std::vector<uint8_t> taken(static_cast<size_t>(c.n_slots()), 0);
    std::vector<int> fill_exps = {10, 11};
    std::vector<int> fill_slots;
    for (size_t i = 0; i < fill_exps.size(); ++i) {
        const int v = c.pick_victim(pinned, &taken);
        EXPECT(v >= 0);
        taken[v] = 1;
        const int old_e = c.slot_expert(v);
        if (old_e >= 0) pinned[old_e] = 1;
        fill_slots.push_back(v);
    }
    EXPECT(fill_slots == (std::vector<int>{1, 2}));
    // Before H2D copies succeed, planned experts must NOT appear as cache hits and old slots stay intact.
    EXPECT(c.lookup(10) == -1 && c.lookup(11) == -1);
    EXPECT(c.lookup(1) == 1 && c.lookup(2) == 2);

    // Commit only the first expert after its H2D copy succeeds; simulate a failure before the second.
    c.install(fill_slots[0], fill_exps[0]);
    EXPECT(c.lookup(10) == 1 && c.lookup(1) == -1);
    EXPECT(c.lookup(11) == -1 && c.lookup(2) == 2);

    // Error recovery invalidates all cache slots.
    c.invalidate_all();
    EXPECT(c.has_empty());
    for (int e = 0; e < 16; ++e) EXPECT(c.lookup(e) == -1);
}

// The cache starts with the experts the profile counts most: the least picked of them leave first
inline void test_seeded_start() {
    LruCache c(8, 3);
    const std::vector<int> hot_first = {6, 2, 5, 0, 1, 3, 4, 7};
    const std::vector<int> slot_expert = backend::seeded_slot_experts(hot_first, 3);
    EXPECT(slot_expert == (std::vector<int>{2, 5, 6}));  // by index, so neighbors copy as one run
    c.seed(slot_expert, hot_first);
    EXPECT(c.lookup(2) == 0 && c.lookup(5) == 1 && c.lookup(6) == 2 && c.lookup(0) == -1);
    EXPECT(c.slot_expert(1) == 5 && !c.has_empty());
    std::vector<uint8_t> pinned(8, 0);
    EXPECT(c.pick_victim(pinned) == 1);  // 5 is the least picked of 6, 2, 5
    c.seed({0, 1, 2}, {});               // no profile: as reset(), the highest index is the newest
    EXPECT(c.pick_victim(pinned) == 0);
}

inline void run_all() {
    test_seeded_start();
    test_empty_slot_fill_selection();
    test_mixed_empty_and_occupied_fill_selection();
    test_deferred_install_and_recover_reset();
}

}  // namespace tona::cuda::test_lru
