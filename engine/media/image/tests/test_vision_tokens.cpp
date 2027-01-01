// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Virtual ids of image rows and M-RoPE positions of a prompt with an image block.
#include <set>
#include <unordered_set>

#include "media/image/image_tokens.h"
#include "testing/test_support.h"

using namespace tona::vision;

namespace {

Plan plan_4x6() {  // 4 x 6 patches: 2 x 3 rows after the merge
    Plan p;
    p.px_w = 96, p.px_h = 64, p.grid_w = 6, p.grid_h = 4;
    return p;
}

Digest hash_of(uint8_t v) { return sha256(&v, 1); }

void test_virtual_ids() {
    const Plan p = plan_4x6();
    std::set<int32_t> seen;
    for (int k = 0; k < p.tokens(); k++) {
        const int32_t id = virtual_id(hash_of(1), p, k);
        EXPECT(is_virtual_id(id) && id >= 0);
        seen.insert(id);
    }
    EXPECT(int(seen.size()) == p.tokens());
    EXPECT(virtual_id(hash_of(1), p, 0) == virtual_id(hash_of(1), p, 0));
    EXPECT(virtual_id(hash_of(1), p, 0) != virtual_id(hash_of(2), p, 0));  // other pixels, other ids
    Plan q = p;
    q.px_w = 128, q.grid_w = 8;  // same pixels at another size
    EXPECT(virtual_id(hash_of(1), p, 0) != virtual_id(hash_of(1), q, 0));
    EXPECT(!is_virtual_id(151936) && !is_virtual_id(0));
}

void check_positions(size_t n, const std::vector<ImageSpan>& spans);

void test_append_and_positions() {
    const Plan p = plan_4x6();
    std::vector<int32_t> ids = {10, 11, 12};  // three text tokens
    std::vector<ImageSpan> spans;
    ImageSpan sp;
    sp.image = 0, sp.plan = p, sp.hash = hash_of(1);
    append_image(ids, spans, sp, {900, 901});
    ids.push_back(20), ids.push_back(21);
    EXPECT(ids.size() == 3 + 1 + 6 + 1 + 2 && ids[3] == 900 && ids[10] == 901 && spans.size() == 1);
    EXPECT(spans[0].begin == 4 && spans[0].rows == 6 && ids[4] == virtual_id(hash_of(1), p, 0));
    check_positions(ids.size(), spans);
}

void check_positions(size_t n, const std::vector<ImageSpan>& spans) {
    const auto pos = mrope_positions(n, spans);
    EXPECT(pos[0].t == 0 && pos[2].h == 2 && pos[3].t == 3);  // the start token is text
    EXPECT(pos[4].t == 4 && pos[4].h == 4 && pos[4].w == 4);  // row 0
    EXPECT(pos[5].h == 4 && pos[5].w == 5 && pos[6].w == 6);  // along the first row of 3
    EXPECT(pos[7].h == 5 && pos[7].w == 4 && pos[9].h == 5 && pos[9].w == 6);
    EXPECT(pos[10].t == 4 + 3 && pos[11].t == 4 + 3 + 1 &&
           pos[12].t == 4 + 3 + 2);  // end token and text: block spans 3
    EXPECT(mrope_positions(3, {}).size() == 3 && mrope_positions(3, {})[2].t == 2);
}

void test_large_image_contiguous_ids() {
    Plan big;
    big.px_w = 5120, big.px_h = 4096, big.grid_w = 320, big.grid_h = 256;  // 20,480 merged image rows
    EXPECT(big.tokens() == 20480);
    const Digest h = hash_of(42);
    const int32_t first = virtual_id(h, big, 0);
    const uint32_t base = static_cast<uint32_t>(first - kVirtualBase);
    std::unordered_set<int32_t> seen;
    seen.reserve(static_cast<size_t>(big.tokens()));
    for (int k = 0; k < big.tokens(); k++) {
        const int32_t id = virtual_id(h, big, k);
        EXPECT(is_virtual_id(id) && id >= 0);
        EXPECT(id == (kVirtualBase | int32_t((base + static_cast<uint32_t>(k)) & 0x3fffffffu)));
        EXPECT(id == virtual_id(h, big, k));  // deterministic across calls
        EXPECT(seen.insert(id).second);
    }
    EXPECT(int(seen.size()) == big.tokens());

    std::vector<int32_t> ids;
    std::vector<ImageSpan> spans;
    ImageSpan sp;
    sp.image = 0, sp.plan = big, sp.hash = h;
    append_image(ids, spans, sp, {900, 901});
    EXPECT(int(ids.size()) == big.tokens() + 2 && spans.size() == 1 && spans[0].rows == big.tokens());
    EXPECT(ids[1] == first && ids[static_cast<size_t>(big.tokens())] == virtual_id(h, big, big.tokens() - 1));
}

void test_optional_delimiters() {
    Plan p = plan_4x6();
    p.extra_rows = 1;  // Pixtral-style 2x3 + 1 [IMG_BREAK] = 7 rows
    EXPECT(p.tokens() == 7);
    ImageSpan sp;
    sp.image = 0, sp.plan = p, sp.hash = hash_of(5);

    // Pixtral: no start delimiter, only end delimiter
    std::vector<int32_t> ids = {10};
    std::vector<ImageSpan> spans;
    append_image(ids, spans, sp, {-1, 902});
    EXPECT(ids.size() == 1 + 7 + 1 && spans.size() == 1 && spans[0].begin == 1 && spans[0].rows == 7);
    EXPECT(is_virtual_id(ids[1]) && ids.back() == 902);

    // Inkling2v: neither start nor end delimiter
    ids = {10}, spans.clear();
    p.extra_rows = 0, sp.plan = p;
    append_image(ids, spans, sp, {-1, -1});
    EXPECT(ids.size() == 1 + 6 && spans.size() == 1 && spans[0].begin == 1 && spans[0].rows == 6);
    EXPECT(is_virtual_id(ids[1]) && is_virtual_id(ids.back()));
}

}  // namespace

int main() {
    return tona::test::run("vision_tokens", [] {
        test_virtual_ids();
        test_append_and_positions();
        test_large_image_contiguous_ids();
        test_optional_delimiters();
    });
}
