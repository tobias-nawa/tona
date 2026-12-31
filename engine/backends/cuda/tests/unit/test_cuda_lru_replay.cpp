// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Replay of the CUDA slot cache after its victim rule moved to core/experts/stamp_lru.h: the same random sequence goes
// to the code as it was before (the oracle below) and to the shared rule, every choice must be equal. HIP's list order
// (ExpertOrder) must pick the same slots as the stamps.
#include <cstdint>
#include <random>
#include <unordered_set>
#include <vector>

#include "backends/cuda/offload/lru_cache.h"
#include "core/experts/expert_order.h"
#include "testing/test_support.h"

namespace {

// The victim loop of cuda/lru_cache.h before the shared rule
int old_cuda_victim(const std::vector<uint64_t>& stamp, const std::vector<int>& slot_exp,
                    const std::vector<uint8_t>& pinned, const std::vector<uint8_t>* taken) {
    int best = -1;
    uint64_t best_stamp = UINT64_MAX;
    for (int s = 0; s < static_cast<int>(stamp.size()); ++s) {
        if (taken && s < static_cast<int>(taken->size()) && (*taken)[s]) continue;
        const int e = slot_exp[s];
        if (e >= 0 && e < static_cast<int>(pinned.size()) && pinned[e]) continue;
        if (stamp[s] < best_stamp) {
            best_stamp = stamp[s];
            best = s;
        }
    }
    return best;
}

struct ReplayMirror {
    std::vector<uint64_t> stamp;
    std::vector<int> slot_exp;
    uint64_t clock = 0;

    explicit ReplayMirror(int n_slots) : stamp(n_slots), slot_exp(n_slots) { reset(false); }

    void reset(bool empty) {
        clock = 0;
        for (int s = 0; s < static_cast<int>(stamp.size()); ++s) {
            slot_exp[s] = empty ? -1 : s;
            stamp[s] = empty ? 0 : ++clock;
        }
    }
};

void run_replay_step(tona::cuda::LruCache& c, ReplayMirror& m, std::mt19937& rng, int n_exp) {
    const int e = static_cast<int>(rng() % n_exp);
    std::vector<uint8_t> pinned(n_exp), taken(c.n_slots());
    for (auto& p : pinned) p = rng() % 5 == 0;
    for (auto& t : taken) t = rng() % 6 == 0;
    const bool use_taken = rng() % 2;
    const int want = old_cuda_victim(m.stamp, m.slot_exp, pinned, use_taken ? &taken : nullptr);
    EXPECT(c.pick_victim(pinned, use_taken ? &taken : nullptr) == want);
    if (rng() % 97 == 0) {
        c.invalidate_all();
        m.reset(true);
    } else if (const int hit = c.lookup(e); hit >= 0) {
        c.touch_slot(hit);
        m.stamp[hit] = ++m.clock;
    } else if (want >= 0) {
        if (m.slot_exp[want] >= 0) EXPECT(c.slot_expert(want) == m.slot_exp[want]);
        c.install(want, e);
        m.slot_exp[want] = e;
        m.stamp[want] = ++m.clock;
    }
}

void test_cuda_cache_replay() {
    std::mt19937 rng(7);
    for (int round = 0; round < 40; ++round) {
        const int n_exp = 8 + static_cast<int>(rng() % 24), n_slots = 2 + static_cast<int>(rng() % 6);
        tona::cuda::LruCache c(n_exp, n_slots);
        ReplayMirror mirror(c.n_slots());
        for (int step = 0; step < 400; ++step) run_replay_step(c, mirror, rng, n_exp);
    }
}

void test_list_order_equals_stamps() {
    std::mt19937 rng(3);
    for (int round = 0; round < 30; ++round) {
        const int n_exp = 16, n_slots = 3 + static_cast<int>(rng() % 5);
        tona::cuda::LruCache c(n_exp, n_slots);
        tona::backend::ExpertOrder o;
        for (int e = 0; e < n_slots; ++e) o.add_front(e, e);
        for (int step = 0; step < 300; ++step) {
            const int e = static_cast<int>(rng() % n_exp);
            std::unordered_set<int> keep;
            std::vector<uint8_t> pinned(n_exp);
            for (int k = 0; k < 3; ++k) {
                const int p = static_cast<int>(rng() % n_exp);
                keep.insert(p), pinned[p] = 1;
            }
            if (const int hit = c.lookup(e); hit >= 0) {
                c.touch_slot(hit);
                o.touch(o.where.find(e));
                continue;
            }
            const int cuda_slot = c.pick_victim(pinned), hip_slot = o.take_slot(&keep);
            EXPECT(cuda_slot == hip_slot);
            if (cuda_slot < 0) continue;
            c.install(cuda_slot, e);
            o.add_front(e, hip_slot);
        }
    }
}

}  // namespace

int main() {
    return tona::test::run("test_cuda_lru_replay", [] {
        test_cuda_cache_replay();
        test_list_order_equals_stamps();
    });
}
