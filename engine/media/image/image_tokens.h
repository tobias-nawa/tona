// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Image spans in the prompt. An image of n rows becomes <start> n x <row> <end> in the token ids, but the row ids are
// not the pad token: each one is a "virtual" id derived from the SHA-256 of the image's pixels, its grid and the row
// number. Everything that compares or stores token ids (prefix match of the prompt cache, checkpoints in RAM and on
// the SSD, their file names) then tells two images apart without knowing about images, and a prefix is valid only if
// every image in it has the same pixels. A virtual id is never a vocabulary id: the prefill replaces the embedding
// lookup of these positions with the encoder's rows (an id >= kVirtualBase can never reach the embedding table).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/image_rows.h"
#include "media/image/preprocess.h"

namespace tona::vision {

constexpr int32_t kVirtualBase = backend::kVirtualIdBase;
constexpr bool is_virtual_id(int32_t id) { return backend::is_virtual_token(id); }

// Id of row k is a 30-bit polynomial in k whose coefficients come from the digest, so two images share a prefix of
// ids only when their digests agree on every row of that prefix (not on the first 30 bits alone). `Poly` is public
// so a test can force a first-row collision.
struct Poly {
    uint32_t a, b, c;
};
int32_t virtual_id(const Poly& p, int k);

// Row k of the image with this pixel hash and plan
int32_t virtual_id(const Digest& hash, const Plan& plan, int k);

struct ImageSpan {
    size_t begin = 0;  // index of the first row in the prompt (the start token is at begin - 1)
    int rows = 0;
    int image = 0;  // index into the request's images
    Plan plan;
    Digest hash{};
};

// Ids of the tokens that open and close an image in the prompt (<|vision_start|>, <|vision_end|>)
struct Delimiters {
    int32_t start, end;
};

// Appends <start> rows <end> and records the span
void append_image(std::vector<int32_t>& ids, std::vector<ImageSpan>& spans, const ImageSpan& image,
                  const Delimiters& d);

// Position ids of the prompt as the Qwen M-RoPE gives them: text advances all three axes together; an image block
// starts at the next free position and its rows take (t = start, h = start + row / grid, w = start + col); the text
// after the block continues at max(h, w) + 1 of the block. Returns one (t, h, w) triple per prompt token.
struct Pos3 {
    int t, h, w;
};
std::vector<Pos3> mrope_positions(size_t n_tokens, const std::vector<ImageSpan>& spans);

}  // namespace tona::vision
