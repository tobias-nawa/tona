// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Choosing the next token: the logits processors of transformers' generate() (repetition penalty over the whole
// sequence, no_repeat_ngram_size over the whole sequence), presence and frequency penalties over the generated
// tokens, then argmax or temperature sampling with top-k and top-p.
#pragma once

#include <cstdint>
#include <random>
#include <unordered_map>
#include <vector>

#include "models/mineru/mineru_model.h"
#include "models/mineru/ngram_ban.h"

namespace tona::mineru {

class Sampler {
public:
    // `prompt` is every token the decoder has seen before the first new one
    Sampler(const Sampling& s, const std::vector<int32_t>& prompt);

    // Edits the logits in place and returns the token to emit; the token joins the sequence.
    int32_t next(std::vector<float>& logits);

private:
    void penalize(std::vector<float>& logits) const;
    int32_t draw(const std::vector<float>& logits);

    Sampling s_;
    NgramBan ban_;
    std::vector<int32_t> seq_;
    size_t prompt_len_;
    std::mt19937_64 rng_;
};

}  // namespace tona::mineru
