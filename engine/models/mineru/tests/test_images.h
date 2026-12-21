// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Synthetic page-like images defined by integer formulas; gen_parity_fixture.py builds the same pixels.
#pragma once

#include <cstdint>
#include <vector>

namespace tona::mineru::test {

// Dark glyph cells in text lines on a light background
inline std::vector<uint8_t> page_like(int w, int h) {
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int line = y / 16, ly = y % 16, cell = x / 6, lx = x % 6;
            const int word_len = 5 + (line * 7) % 6;
            const bool ink = ly >= 3 && ly < 12 && lx < 4 && (cell * 31 + line * 17) % 11 != 0 &&
                             cell % (word_len + 2) < word_len && line % 3 != 2;
            const uint8_t v = ink ? static_cast<uint8_t>(30 + (cell * 13 + ly * 5) % 40) : 245;
            uint8_t* p = &px[(static_cast<size_t>(y) * w + x) * 3];
            p[0] = v;
            p[1] = v;
            p[2] = static_cast<uint8_t>(v + (ink ? 0 : (line % 2) * 6));
        }
    }
    return px;
}

}  // namespace tona::mineru::test
