// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The victim rule of an expert slot cache that keeps one use stamp per slot: the eligible slot with the smallest
// stamp, the lowest index on a tie. Shared by the CUDA slot cache (backends/cuda/offload/lru_cache.h) and the Metal
// arena cache (backends/metal/arena_txn.h), which differ only in which slots may be taken: the CUDA cache skips slots
// that hold a protected expert or are reserved in this pass, the Metal arena skips freed blocks and slots used at the
// current tick. The list order of core/experts/expert_order.h makes the same choice for plain LRU; the replay test
// (core/tests/test_stamp_lru.cpp) feeds one sequence to both. Host code only.
#pragma once

#include <cstdint>

namespace tona::backend {

// `stamp(i)` is the use stamp of slot i, `eligible(i)` says whether the slot may be taken; -1 if none may
template <class Stamp, class Eligible>
int least_recent_slot(int n_slots, Stamp stamp, Eligible eligible) {
    int best = -1;
    uint64_t best_stamp = 0;
    for (int s = 0; s < n_slots; ++s) {
        if (!eligible(s)) continue;
        const uint64_t t = stamp(s);
        if (best < 0 || t < best_stamp) {
            best = s;
            best_stamp = t;
        }
    }
    return best;
}

}  // namespace tona::backend
