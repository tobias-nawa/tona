// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A virtual token id never reaches an embedding table: the row lookup of the backends either serves it from the
// encoder's rows or throws.
#include <vector>

#include "core/image_rows.h"
#include "media/image/image_tokens.h"
#include "testing/test_support.h"

using namespace tona;

// The decode steps rotate at cache index + delta: 0 for text, the image block's saving behind it
void check_rope_delta() {
    std::vector<backend::RopePos> rope;
    rope.reserve(11);
    for (int i = 0; i < 3; i++) rope.push_back({i, i, i});  // three text tokens
    EXPECT(backend::rope_delta_after(rope, 3) == 0 && backend::rope_delta_after({}, 0) == 0);
    for (int k = 0; k < 6; k++) rope.push_back({3, 3 + k / 3, 3 + k % 3});  // a 2 x 3 block of the merged grid
    for (int i = 0; i < 2; i++) rope.push_back({6 + i, 6 + i, 6 + i});      // the block spans 3: text continues at 6
    EXPECT(backend::rope_delta_after(rope, 9) == -3);   // end of the block: next position 6, cache index 9
    EXPECT(backend::rope_delta_after(rope, 11) == -3);  // the text after it keeps the delta (6 rows took 3 positions)
    EXPECT(backend::rope_delta_after(rope, 99) == 0);
}

int main() {
    return tona::test::run("image_rows", [] {
        vision::Digest h{};
        h[0] = 7;
        vision::Plan plan;
        plan.px_w = 32, plan.px_h = 32, plan.grid_w = 2, plan.grid_h = 2;
        const int32_t id = vision::virtual_id(h, plan, 0);
        EXPECT(backend::is_virtual_token(id) && vision::is_virtual_id(id));
        EXPECT(!backend::is_virtual_token(151935) && !backend::is_virtual_token(0));
        const std::vector<float> row = {1.0f, 2.0f};
        backend::ImageRows rows;
        rows.width = 2;
        rows.lookup = [&](int32_t i) { return i == id ? row.data() : nullptr; };
        EXPECT(backend::image_row(&rows, id) == row.data());
        EXPECT(tona::test::throws([&] { backend::image_row(&rows, id + 1); }));  // not registered
        EXPECT(tona::test::throws([&] { backend::image_row(nullptr, id); }));    // backend without image rows
        backend::ImageRows empty;
        EXPECT(tona::test::throws([&] { backend::image_row(&empty, id); }));
        check_rope_delta();
    });
}
