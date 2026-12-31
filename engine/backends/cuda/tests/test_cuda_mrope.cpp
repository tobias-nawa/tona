// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The axis choice of the CUDA M-RoPE kernels without a card: sections 11, 11, 10 over the 32 rotated pairs, plain
// positions when a token carries no axes.
#include <array>

#include "backends/cuda/kernels/mrope.h"
#include "core/image_rows.h"
#include "testing/test_support.h"

int main() {
    return tona::test::run("cuda_mrope", [] {
        using tona::cuda::kern::mrope_pair_pos;
        const std::array<int32_t, 3> axes = {100, 7, 9};  // time, height, width of an image token
        std::array<int, 3> count{};
        for (int pair = 0; pair < 32; ++pair) {
            const int pos = mrope_pair_pos(pair, axes.data(), 55);
            EXPECT(pos == axes[pair % 3]);
            count[pair % 3]++;
        }
        EXPECT(count[0] == 11 && count[1] == 11 && count[2] == 10);  // the sections of the model
        for (int pair = 0; pair < 32; ++pair) EXPECT(mrope_pair_pos(pair, nullptr, 55) == 55);
        // Text carries one position on all three axes: the same angles as the plain RoPE
        const std::array<int32_t, 3> text = {55, 55, 55};
        for (int pair = 0; pair < 32; ++pair) EXPECT(mrope_pair_pos(pair, text.data(), 0) == 55);
        // The MTP head embeds row 0 for an image row and the id itself for text, so the draft after an image reads the
        // row of the text token that follows it
        using tona::backend::kVirtualIdBase;
        using tona::backend::table_id;
        EXPECT(table_id(kVirtualIdBase) == 0 && table_id(kVirtualIdBase + 7) == 0);
        EXPECT(table_id(0) == 0 && table_id(151645) == 151645 && table_id(kVirtualIdBase - 1) == kVirtualIdBase - 1);
    });
}
