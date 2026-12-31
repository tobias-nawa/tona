// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The lendable block of the CUDA backends (lend_block.h): the prefill part keeps the offsets it has without extras, the
// extra layers of a loan follow it without overlap and at 256-byte alignment, and a request is covered by the fewest
// last layers. Host only.
#include <cstddef>
#include <vector>

#include "backends/cuda/cache_rule/lend_block.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda;

// Bytes of the slots of a layer: three matrices, each rounded to 256 bytes, as the weight loaders add them up
size_t layer_bytes(size_t slots, size_t gate, size_t up, size_t down) {
    auto up256 = [](size_t n) { return (n + 255) / 256 * 256; };
    return up256(slots * gate) + up256(slots * up) + up256(slots * down);
}

std::vector<size_t> model(int n_layers, size_t slots) {
    std::vector<size_t> v;
    v.reserve(static_cast<size_t>(n_layers));
    for (int l = 0; l < n_layers; ++l)
        v.push_back(layer_bytes(slots + static_cast<size_t>(l % 3), 1500 + l, 1500, 2100));
    return v;
}

void test_prefill_part_is_unchanged() {
    const std::vector<size_t> u = model(40, 141);
    const LendBlock plain = plan_lend_block(u, 6, 0, 20);
    const LendBlock wide = plan_lend_block(u, 6, plain.prefill_bytes + 5 * u[30], 20);
    EXPECT(plain.extra == 0 && wide.extra > 0);
    EXPECT(wide.prefill_bytes == plain.prefill_bytes);
    // the first layers of the block lie at the same offsets with and without extras
    for (int l = plain.first; l < plain.n_units; ++l) EXPECT(wide.offset_of(l) == plain.offset_of(l));
    EXPECT(wide.first == plain.first);
}

void test_extras_follow_without_overlap() {
    const std::vector<size_t> u = model(40, 141);
    const LendBlock b = plan_lend_block(u, 6, 3 * u[0] + 6 * u[39], 20);
    EXPECT(b.extra > 0);
    size_t covered = 0;
    for (int l = b.first - b.extra; l < b.n_units; ++l) {
        EXPECT(b.offset_of(l) % 256 == 0);
        EXPECT(b.offset_of(l) + u[static_cast<size_t>(l)] <= b.total_bytes);
        covered += u[static_cast<size_t>(l)];
    }
    EXPECT(covered == b.total_bytes);                     // no gap, no overlap: the sizes add up to the block
    EXPECT(b.offset_of(b.first - 1) == b.prefill_bytes);  // the extra nearest to the prefill part comes first
    EXPECT(b.total_bytes >= 3 * u[0] + 6 * u[39] || b.units() == 20);
}

void test_request_covered_by_fewest_last_layers() {
    const std::vector<size_t> u = model(40, 141);
    const LendBlock b = plan_lend_block(u, 6, 10 * u[20], 20);
    const size_t want = 8 * u[30];
    const int k = b.units_for(want);
    EXPECT(k > 0 && k <= b.units());
    size_t sum = 0;
    for (int i = 0; i < k; ++i) sum += b.unit_bytes_at(i);
    EXPECT(sum >= want);
    EXPECT(sum - b.unit_bytes_at(k - 1) < want);  // one layer fewer would not hold it
    EXPECT(b.units_for(b.total_bytes + 1) == 0);  // more than the block holds: nothing
    // the layers a loan evicts are those whose bytes it takes: the prefix [0, sum) of the block
    EXPECT(b.evict_start(3) == b.first);  // inside the prefill part: its first layers
    const int all = b.n_units - b.first;
    EXPECT(b.evict_start(all) == b.first);
    EXPECT(b.evict_start(all + 2) == b.first - 2);  // beyond it: the nearest extras too, up to the last layer
    EXPECT(b.evict_start(b.units()) == b.first - b.extra);
}

void test_limits() {
    const std::vector<size_t> u = model(40, 141);
    const LendBlock capped = plan_lend_block(u, 6, size_t{1} << 40, 40);
    EXPECT(capped.units() == 40);  // takes all layers when asked for more than they hold
    const LendBlock bounded = plan_lend_block(u, 6, size_t{1} << 40, 20);
    EXPECT(bounded.units() == 20);  // a caller's bound is kept
    const LendBlock tiny = plan_lend_block(model(4, 141), 3, size_t{1} << 40, 20);
    EXPECT(tiny.units() == 4 && tiny.first - tiny.extra == 0);  // never before the first layer
}

}  // namespace

int main() {
    return tona::test::run("lend block", [] {
        test_prefill_part_is_unchanged();
        test_extras_follow_without_overlap();
        test_request_covered_by_fewest_last_layers();
        test_limits();
    });
}
