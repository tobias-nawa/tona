// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for CUDA MoE lookahead prefetch candidate filtering and bounds checks (no CUDA SDK required).
#include <climits>
#include <cstdint>
#include <utility>
#include <vector>

#include "backends/cuda/offload/prefetch_filter.h"
#include "backends/cuda/plan.h"
#include "testing/test_support.h"

namespace {

using tona::cuda::LruCache;
using tona::cuda::mark_prefetch_mask;
using tona::cuda::plan_prefetch_copies;
using tona::cuda::PrefetchRequest;

struct CopyRecorder {
    std::vector<std::pair<int, int>>* copies = nullptr;
    int k_experts = 0;
    int k_slots = 0;

    void operator()(int e, int slot) const {
        if (k_experts > 0) EXPECT(e >= 0 && e < k_experts);
        if (k_slots > 0) EXPECT(slot >= 0 && slot < k_slots);
        if (copies) copies->emplace_back(e, slot);
    }
};

void test_out_of_range_candidates_skipped() {
    constexpr int kExperts = 16;
    constexpr int kSlots = 4;
    constexpr int kStride = 24;
    LruCache cache(kExperts, kSlots);  // slots hold experts 0, 1, 2, 3
    std::vector<uint8_t> mask(kExperts, 0);
    std::vector<uint8_t> seen(kExperts, 0);

    // Candidate row mixes sentinel/garbage values with valid non-resident experts 7 and 11.
    std::vector<int> cand(kStride, -1);
    cand[0] = -1;
    cand[1] = 1 << 30;
    cand[2] = INT_MIN;
    cand[3] = INT_MAX;
    cand[4] = kExperts;
    cand[5] = kExperts + 5;
    cand[6] = 7;
    cand[7] = 11;
    cand[8] = 2;  // resident and protected in mask

    std::vector<std::pair<int, int>> copies;
    const int issued = plan_prefetch_copies({cand.data(), 1, kStride, 8, 4}, cache, mask, seen,
                                            CopyRecorder{&copies, kExperts, kSlots});

    EXPECT(issued == 2);
    EXPECT(copies.size() == 2);
    EXPECT(copies[0].first == 7);
    EXPECT(copies[1].first == 11);
    EXPECT(cache.lookup(7) == copies[0].second);
    EXPECT(cache.lookup(11) == copies[1].second);
    EXPECT(cache.lookup(2) >= 0);  // protected by mask, never evicted
    EXPECT(mask[2] == 1 && mask[7] == 1 && mask[11] == 1);
    EXPECT(mask[0] == 0 && mask[1] == 0 && mask[3] == 0);
}

void test_small_expert_count_dedup_and_rank_order() {
    constexpr int kExperts = 8;  // smaller than Lookahead::kK (24)
    constexpr int kSlots = 4;    // initially holds 0, 1, 2, 3
    constexpr int kStride = 24;
    constexpr int kNb = 2;
    LruCache cache(kExperts, kSlots);
    std::vector<uint8_t> mask(kExperts, 0);
    std::vector<uint8_t> seen(kExperts, 0);

    // Token 0: [5, 6, 7, 4, -1, ...]; Token 1: [6, 7, 5, -1, ...] (duplicates + -1 tail).
    std::vector<int> cand(static_cast<size_t>(kNb) * kStride, -1);
    cand[0] = 5;
    cand[1] = 6;
    cand[2] = 7;
    cand[3] = 4;
    cand[kStride + 0] = 6;
    cand[kStride + 1] = 7;
    cand[kStride + 2] = 5;

    std::vector<std::pair<int, int>> copies;
    const int issued =
        plan_prefetch_copies({cand.data(), kNb, kStride, 8, 3}, cache, mask, seen, CopyRecorder{&copies});

    // Rank 0 visits token 0 -> 5, token 1 -> 6; rank 1 visits token 0 -> 6 (dedup), token 1 -> 7.
    EXPECT(issued == 3);
    EXPECT(copies.size() == 3);
    EXPECT(copies[0].first == 5 && copies[1].first == 6 && copies[2].first == 7);
    EXPECT(cache.lookup(5) >= 0 && cache.lookup(6) >= 0 && cache.lookup(7) >= 0);
}

void test_uneven_moe_rejects_ids_above_layer_n_expert() {
    // Mirrors Bolt uneven MoE: scratch masks sized to n_expert_max (496), layer cache has only 12 experts.
    constexpr int kLayerExperts = 12;
    constexpr int kMaxExperts = 496;
    constexpr int kSlots = 4;
    constexpr int kStride = 24;
    LruCache cache(kLayerExperts, kSlots);
    std::vector<uint8_t> mask(kMaxExperts, 1);  // pre-filled with 1s to verify full reset
    std::vector<uint8_t> seen(kMaxExperts, 1);

    std::vector<int> cand(kStride, -1);
    cand[0] = 12;   // == layer n_expert, invalid for this layer even though < mask.size()
    cand[1] = 255;  // < n_expert_max, still invalid for this layer
    cand[2] = 9;    // valid non-resident

    std::vector<std::pair<int, int>> copies;
    const int issued = plan_prefetch_copies({cand.data(), 1, kStride, 8, 4}, cache, mask, seen, CopyRecorder{&copies});

    EXPECT(issued == 1);
    EXPECT(copies.size() == 1 && copies[0].first == 9);
    EXPECT(mask[9] == 1 && mask[12] == 0 && mask[255] == 0);
}

void test_rank_limit_clamped_and_full_cache_returns_partial() {
    constexpr int kExperts = 16;
    constexpr int kSlots = 3;  // initially holds 0, 1, 2
    constexpr int kStride = 4;
    LruCache cache(kExperts, kSlots);
    std::vector<uint8_t> mask(kExperts, 0);
    std::vector<uint8_t> seen(kExperts, 0);

    // Protect resident 0 and 1 via cand; only slot holding 2 is evictable.
    // Request rank_limit = 64 (> stride = 4) and max_copies = 4: must clamp rank and return 1 after 2 is evicted.
    const std::vector<int> cand = {0, 1, 10, 11};
    std::vector<std::pair<int, int>> copies;
    const int issued = plan_prefetch_copies({cand.data(), 1, kStride, 64, 4}, cache, mask, seen, CopyRecorder{&copies});

    EXPECT(issued == 1);
    EXPECT(copies.size() == 1 && copies[0].first == 10);
    EXPECT(cache.lookup(0) >= 0 && cache.lookup(1) >= 0 && cache.lookup(10) >= 0);
    EXPECT(cache.lookup(2) < 0 && cache.lookup(11) < 0);
}

void test_degenerate_requests_noop() {
    LruCache cache(8, 2);
    std::vector<uint8_t> mask(8, 1);
    std::vector<uint8_t> seen(8, 0);
    std::vector<uint8_t> empty;
    const std::vector<int> cand(24, 5);
    std::vector<std::pair<int, int>> copies;

    EXPECT(plan_prefetch_copies({nullptr, 1, 24, 8, 2}, cache, mask, seen, CopyRecorder{&copies}) == 0);
    EXPECT(plan_prefetch_copies({cand.data(), 0, 24, 8, 2}, cache, mask, seen, CopyRecorder{&copies}) == 0);
    EXPECT(plan_prefetch_copies({cand.data(), 1, 0, 8, 2}, cache, mask, seen, CopyRecorder{&copies}) == 0);
    EXPECT(plan_prefetch_copies({cand.data(), 1, 24, 8, 0}, cache, mask, seen, CopyRecorder{&copies}) == 0);
    EXPECT(plan_prefetch_copies({cand.data(), 1, 24, 8, 2}, cache, empty, seen, CopyRecorder{&copies}) == 0);
    mark_prefetch_mask(PrefetchRequest{nullptr, 1, 24, 8, 2}, 8, mask);
    for (uint8_t v : mask) EXPECT(v == 0);
    EXPECT(copies.empty());
}

}  // namespace

int main() {
    return tona::test::run("cuda prefetch filter", [] {
        test_out_of_range_candidates_skipped();
        test_small_expert_count_dedup_and_rank_order();
        test_uneven_moe_rejects_ids_above_layer_n_expert();
        test_rank_limit_clamped_and_full_cache_returns_partial();
        test_degenerate_requests_noop();
    });
}
