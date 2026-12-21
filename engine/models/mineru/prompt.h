// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The chat prompt of a request as token ids, and the multimodal rotary position of every token (get_rope_index of the
// Qwen2-VL reference).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/mineru/hparams.h"

namespace tona::mineru {

struct Pos3 {
    int t = 0, h = 0, w = 0;
};

struct Prompt {
    std::vector<int32_t> ids;
    std::vector<Pos3> pos;
    int image_first = -1;  // index of the first image pad token, -1 without an image
    int image_tokens = 0;
    int next_pos = 0;  // the position of the first generated token (all three components)
};

// The ids of the tokens the template writes itself and the tokens that end a generation
struct SpecialTokens {
    int32_t im_start = -1, im_end = -1, vision_start = -1, vision_end = -1, image_pad = -1;
    std::vector<int32_t> stop;  // end of turn and end of text, as generation_config.json lists them
};
SpecialTokens find_special_tokens(const Tokenizer& tok);  // throws when the vocabulary lacks one of them

// system / user(image, text) / assistant turn, as chat_template.jinja renders it. merged_h and merged_w are the
// image grid after the 2 x 2 merge (0 for a request without an image). User text is never parsed for special tokens.
Prompt build_prompt(const Tokenizer& tok, const SpecialTokens& sp, const std::string& system, const std::string& user,
                    int merged_h, int merged_w);

// Rotary position of every token given the image position in ids: text counts up, the image tokens take
// (start, start + row, start + col), the text after the image continues from start + max(rows, cols).
std::vector<Pos3> rope_positions(const std::vector<int32_t>& ids, int32_t image_pad, int merged_h, int merged_w,
                                 int& next_pos);

}  // namespace tona::mineru
