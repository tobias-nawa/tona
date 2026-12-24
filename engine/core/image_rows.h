// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Rows of the vision encoder for the prefill. A prompt with images carries virtual token ids (vision/image_tokens.h)
// at the image rows; the embedding step of a backend replaces the table lookup of such an id with the row from here.
// An id from kVirtualIdBase on is never a vocabulary id: it must not reach the embedding table, and a backend that
// cannot read it fails instead of reading outside the table.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tona::backend {

constexpr int32_t kVirtualIdBase = 0x40000000;
constexpr bool is_virtual_token(int32_t id) { return id >= kVirtualIdBase; }
// The id a table lookup may read for `id`: an image row has no table row, the MTP head embeds row 0 there (the trunk
// verifies every draft, so only drafts inside an image would suffer, and none is drafted there)
constexpr int32_t table_id(int32_t id) { return is_virtual_token(id) ? 0 : id; }

// RoPE position of one prompt token on the three M-RoPE axes (time, height, width)
struct RopePos {
    int32_t t, h, w;
};

struct ImageRows {
    int width = 0;                                   // floats per row: the hidden size of the language model
    std::function<const float*(int32_t id)> lookup;  // row of a virtual id; nullptr: the id is not registered
    // One entry per prompt token (from token 0): the M-RoPE positions of the whole prompt. The text after an image
    // continues at max(h, w) + 1 of the image, so the cache index and the RoPE position part ways by rope_delta
    std::vector<RopePos> rope;
};

// RoPE position minus cache index of the next token after the first `end` tokens: 0 for text only. Every token after
// the last image has the same position on all axes, so the result is exact there (the decode steps use it).
inline int64_t rope_delta_after(const std::vector<RopePos>& rope, int64_t end) {
    if (end <= 0 || end > (int64_t)rope.size()) return 0;
    const RopePos& p = rope[(size_t)end - 1];
    return (int64_t)std::max({p.t, p.h, p.w}) + 1 - end;
}

// The row for id, or throws: a virtual id the request did not register (or a backend without image rows) is a bug
inline const float* image_row(const ImageRows* rows, int32_t id) {
    const float* r = rows && rows->lookup ? rows->lookup(id) : nullptr;
    if (!r) throw std::runtime_error("image row " + std::to_string(id) + " is not available");
    return r;
}

}  // namespace tona::backend
