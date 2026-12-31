// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The lendable state block (core/memory/state_block.h): a block without a complete list of pieces stops the start, the
// runs it names save exactly the live rows, and a block overwritten whole (padding included) comes back bit-identical
// where the chat reads it. Host only: the "device" is a byte vector.
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "core/memory/state_block.h"
#include "testing/test_support.h"

namespace {

using namespace tona::backend;

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::logic_error&) {
        return true;
    }
    return false;
}

// The block of a cache of 3 layers, 32 rows of 8 bytes each, padded to 256 bytes per layer, and a ring of 32 bytes
StateBlock model_block() {
    constexpr size_t layer = 256;
    StateBlock b(3 * layer + 32 + 64);
    b.add({"kv", 0, 3 * layer, StateRule::RowsPrefix, layer, 8});
    b.add({"ring", 3 * layer, 32, StateRule::Whole});
    b.add({"padding", 3 * layer + 32, 64, StateRule::Scratch});
    b.seal();
    return b;
}

void test_rejects_incomplete_lists() {
    StateBlock gap(512);
    gap.add({"kv", 0, 256, StateRule::Whole});
    EXPECT(throws([&] { gap.seal(); }));  // the second half has no owner
    StateBlock overlap(512);
    overlap.add({"a", 0, 300, StateRule::Whole});
    overlap.add({"b", 256, 256, StateRule::Whole});
    EXPECT(throws([&] { overlap.seal(); }));
    StateBlock outside(100);
    EXPECT(throws([&] { outside.add({"x", 64, 64, StateRule::Whole}); }));
    EXPECT(throws([&] { outside.add({"", 0, 64, StateRule::Whole}); }));
    EXPECT(throws([&] { outside.add({"rows", 0, 96, StateRule::RowsPrefix, 40, 0}); }));  // no row size
    EXPECT(throws([&] { outside.add({"rows", 0, 96, StateRule::RowsPrefix, 50, 8}); }));  // 50 does not hold rows of 8
    StateBlock unsealed(64);
    unsealed.add({"a", 0, 64, StateRule::Whole});
    EXPECT(throws([&] { unsealed.runs(1); }));  // nothing is saved from a block nobody checked
}

void test_runs_follow_the_position() {
    const StateBlock b = model_block();
    EXPECT(b.saved_bytes(0) == 32);  // the ring alone
    EXPECT(b.saved_bytes(5) == 3 * 5 * 8 + 32);
    EXPECT(b.saved_bytes(16) == 3 * 16 * 8 + 32);
    EXPECT(b.saved_bytes(1000) == 3 * 32 * 8 + 32);  // a position beyond the rows saves the rows there are
    const std::vector<StateBlock::Run> r = b.runs(5);
    EXPECT(r.size() == 4 && r[0].offset == 0 && r[0].bytes == 40 && r[1].offset == 256 && r[2].offset == 512);
}

// Two chats of one cache: the first owns rows [0, 10), the second rows [20, 30); both live parts are saved, the rows
// between them are not
void test_two_regions() {
    const StateBlock b = model_block();
    const std::vector<RowSpan> live{{0, 6}, {20, 4}};
    EXPECT(b.saved_bytes(live) == 3 * (6 + 4) * 8 + 32);
    const std::vector<StateBlock::Run> r = b.runs(live);
    EXPECT(r.size() == 7 && r[0].offset == 0 && r[0].bytes == 48 && r[1].offset == 160 && r[1].bytes == 32);
    EXPECT(b.saved_bytes(std::vector<RowSpan>{{30, 10}}) == 3 * 2 * 8 + 32);  // cut at the 32 rows of a section
}

// Fill the live part, save by the runs, overwrite everything with a pattern, restore: the live rows are identical and
// nothing the chat reads changed
void test_pattern_over_the_whole_block() {
    const StateBlock b = model_block();
    for (const size_t pos : {size_t{0}, size_t{1}, size_t{7}, size_t{16}, size_t{32}}) {
        std::vector<uint8_t> dev(b.bytes());
        for (size_t i = 0; i < dev.size(); ++i) dev[i] = static_cast<uint8_t>(i * 31 + 7);
        const std::vector<uint8_t> before = dev;
        std::vector<std::vector<uint8_t>> host;
        for (const StateBlock::Run& r : b.runs(pos))
            host.emplace_back(dev.begin() + r.offset, dev.begin() + r.offset + r.bytes);
        std::memset(dev.data(), 0xA5, dev.size());  // the reader works in the whole block, padding included
        size_t k = 0;
        for (const StateBlock::Run& r : b.runs(pos)) std::memcpy(dev.data() + r.offset, host[k++].data(), r.bytes);
        for (size_t layer = 0; layer < 3; ++layer)
            for (size_t row = 0; row < pos; ++row)
                for (size_t c = 0; c < 8; ++c)
                    EXPECT(dev[layer * 256 + row * 8 + c] == before[layer * 256 + row * 8 + c]);
        for (size_t i = size_t{3} * 256; i < size_t{3} * 256 + 32; ++i) EXPECT(dev[i] == before[i]);  // the ring
        if (pos < 32) EXPECT(dev[pos * 8] == 0xA5);  // what lies above the position is not restored
    }
}

}  // namespace

int main() {
    return tona::test::run("state_block", [] {
        test_rejects_incomplete_lists();
        test_runs_follow_the_position();
        test_two_regions();
        test_pattern_over_the_whole_block();
    });
}
