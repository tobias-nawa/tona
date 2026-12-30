// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// core/memory/page_split.h: the split never holds fewer slots than equal pages, keeps the minimum in every layer, and
// stays within two slots of the best (in all layers together) split (found by trying all of them) on small cases.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "core/memory/page_split.h"
#include "core/memory/page_take.h"
#include "core/memory/slot_record.h"
#include "testing/test_support.h"

namespace {

using namespace tona::backend;
constexpr size_t kMiB = size_t{1} << 20;

int uniform_slots(int pages, int layers, size_t record, size_t granule) {
    const int p = pages / layers, rem = pages % layers;
    const auto f = [&](int n) { return static_cast<int>(static_cast<size_t>(n) * granule / record); };
    return (layers - rem) * f(p) + rem * f(p + 1);
}

// The most slots over all ways to share the pages (every layer at least pmin pages), by dynamic programming
int best_slots(int pages, int layers, size_t record, size_t granule, int pmin) {
    const auto f = [&](int n) { return static_cast<int>(static_cast<size_t>(n) * granule / record); };
    std::vector<int> dp(static_cast<size_t>(pages) + 1, -1), next;
    dp[0] = 0;
    for (int l = 0; l < layers; ++l) {
        next.assign(dp.size(), -1);
        for (int used = 0; used <= pages; ++used) {
            if (dp[static_cast<size_t>(used)] < 0) continue;
            for (int p = pmin; used + p <= pages; ++p)
                next[static_cast<size_t>(used) + static_cast<size_t>(p)] = std::max(
                    next[static_cast<size_t>(used) + static_cast<size_t>(p)], dp[static_cast<size_t>(used)] + f(p));
        }
        dp = next;
    }
    return dp[static_cast<size_t>(pages)];
}

struct SplitStats {
    int cases = 0;
    int worse_than_uniform = 0;
    int off_by_more_than_two = 0;
};

void check_split_case(size_t record, int layers, int pages, SplitStats& stats) {
    const PageSplit s = split_pages(pages, layers, record, 2 * kMiB, 1);
    if (s.pages.empty()) return;
    const int pmin = static_cast<int>((record + 2 * kMiB - 1) / (2 * kMiB));
    const int best = best_slots(pages, layers, record, 2 * kMiB, pmin);
    ++stats.cases;
    if (s.total_slots < uniform_slots(pages, layers, record, 2 * kMiB)) ++stats.worse_than_uniform;
    if (s.total_slots < best - 2) ++stats.off_by_more_than_two;
    EXPECT(s.total_slots <= best);
    int sum = 0;
    for (const int p : s.pages) sum += p;
    EXPECT(sum == pages);
    for (const int n : s.slots) EXPECT(n >= 1);
}

void test_split_against_the_best() {
    SplitStats stats;
    for (const size_t record : {size_t{1700} * 1024, size_t{3} * kMiB / 2, size_t{1} * kMiB, size_t{2900} * 1024}) {
        for (int layers = 2; layers <= 6; ++layers) {
            for (int pages = layers * 3; pages <= layers * 14; ++pages) check_split_case(record, layers, pages, stats);
        }
    }
    std::printf("split: %d cases, %d worse than equal pages, %d more than two slots from the best\n", stats.cases,
                stats.worse_than_uniform, stats.off_by_more_than_two);
    EXPECT(stats.cases > 100 && stats.worse_than_uniform == 0 && stats.off_by_more_than_two == 0);
}

void test_split_of_a_real_layer_count() {
    // 40 layers, a record of 1.7 MiB: 17 pages hold 20 records exactly
    const PageSplit s = split_pages(40 * 9 + 5, 40, size_t{1700} * 1024, 2 * kMiB, 8);
    EXPECT(s.pages.size() == 40 && s.total_slots >= 40 * 10);
    EXPECT(split_pages(10, 40, size_t{1700} * 1024, 2 * kMiB, 8).pages.empty());  // too few pages for the minimum
}

void test_slot_record() {
    const SlotRecord r = make_slot_record(1000, 1000, 1500, 16);
    EXPECT(r.offset[0] == 0 && r.offset[1] == 1008 && r.offset[2] == 2016 && r.stride == 3520);
    for (const size_t o : r.offset) EXPECT(o % 16 == 0);
    EXPECT(r.stride % 16 == 0 && r.stride >= r.bytes[0] + r.bytes[1] + r.bytes[2]);
    const SlotRecord a = make_slot_record(1024, 1024, 2048, 16);  // already aligned: no padding
    EXPECT(a.stride == 4096 && a.offset[2] == 2048);
}

void test_take_order() {
    const std::vector<int> pages = {10, 10, 10, 10}, least = {4, 4, 4, 4};
    TakePlan t = plan_take(3, 5, pages, least);
    EXPECT(t.ok && t.from_free == 3 && t.give == std::vector<int>({0, 0, 0, 0}));  // free pages first
    t = plan_take(9, 2, pages, least);
    EXPECT(t.ok && t.from_free == 2 && t.give == std::vector<int>({0, 0, 1, 6}));  // then the last layer, to its least
    EXPECT(!plan_take(30, 0, pages, least).ok);                                    // 24 spare only
    EXPECT(!plan_take(-1, 0, pages, least).ok && plan_take(0, 0, pages, least).ok);
}

}  // namespace

int main() {
    test_split_against_the_best();
    test_split_of_a_real_layer_count();
    test_slot_record();
    test_take_order();
    return tona::test::finish("page_split");
}
