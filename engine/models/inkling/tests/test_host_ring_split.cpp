// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The experts of a layer in VRAM need not be the ids [0, n): every expert is in exactly one place, each part of the
// device ring reaches its own bytes of the host block, and no expert in VRAM gets a host pointer.
#include <algorithm>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#include "models/inkling/host_ring_split.h"
#include "testing/test_support.h"

using namespace tona::inkling;

namespace {

// bytes of the host block that a part copies, then read through the offsets the launch uses
void check_split(const std::vector<int>& hot_first, int vram, int n_expert, int part_experts) {
    const int64_t eb = 4096;
    const ExpertSplit s = split_experts(hot_first, vram, n_expert);
    EXPECT((int)s.host_ids.size() == n_expert - vram);
    EXPECT(std::is_sorted(s.host_ids.begin(), s.host_ids.end()));  // the host block is in index order
    const std::vector<int64_t> res = resident_offsets(s, eb);
    // the host block as the loader fills it: the experts that are not in VRAM, in index order, one after the other
    std::vector<int> block;
    for (int e = 0; e < n_expert; ++e)
        if (s.vram_slot[(size_t)e] < 0) block.push_back(e);
    std::set<int> seen;
    for (int lo = 0; lo < n_expert - vram; lo += part_experts) {
        const int hi = std::min(n_expert - vram, lo + part_experts);
        const std::vector<int64_t> off = ring_part_offsets(s, lo, hi, eb);
        for (int e = 0; e < n_expert; ++e) {
            if (off[(size_t)e] < 0) continue;
            EXPECT(res[(size_t)e] < 0);     // never a pointer for an expert in VRAM
            EXPECT(seen.insert(e).second);  // in exactly one part
            // the copy reads the host block from lo * eb: this expert's own bytes sit at its rank in the block
            const int64_t source = (int64_t)lo * eb + off[(size_t)e];
            EXPECT(block[(size_t)(source / eb)] == e);  // the bytes at that place belong to this expert
        }
    }
    EXPECT((int)seen.size() == n_expert - vram);
    for (int e = 0; e < n_expert; ++e) EXPECT((res[(size_t)e] >= 0) != (seen.count(e) > 0));  // one place each
}

void test_every_second_id_and_a_permutation() {
    const int E = 128;
    std::vector<int> evens;
    for (int e = 0; e < E; e += 2) evens.push_back(e);
    check_split(evens, 64, E, 37);
    std::vector<int> perm(E);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(7);
    std::shuffle(perm.begin(), perm.end(), rng);
    check_split(perm, 55, E, 38);
    check_split(perm, 1, E, 5);
    check_split(perm, 127, E, 64);
}

void test_the_old_order_is_a_special_case() {
    const ExpertSplit s = split_experts({}, 40, 128);
    EXPECT(s.host_ids.front() == 40 && s.host_ids.back() == 127);
    EXPECT(s.vram_slot[3] == 3 && s.vram_slot[40] == -1);
    check_split({}, 40, 128, 24);
}

}  // namespace

int main() {
    test_every_second_id_and_a_permutation();
    test_the_old_order_is_a_special_case();
    return tona::test::finish("host_ring_split");
}
