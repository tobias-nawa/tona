// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for LruCache victim selection with reserved slots (empty-slot fill collision fix).
#pragma once

#include <cstdint>
#include <vector>

#include "backends/cuda/plan.h"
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

inline void run_all() {
    test_empty_slot_fill_selection();
    test_mixed_empty_and_occupied_fill_selection();
}

}  // namespace tona::cuda::test_lru
