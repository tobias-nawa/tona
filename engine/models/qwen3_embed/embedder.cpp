// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/qwen3_embed/embedder.h"

#include <cmath>
#include <format>
#include <stdexcept>

namespace tona::qwen3_embed {

void check_sequence(const Dims& d, const std::vector<int32_t>& seq) {
    if (seq.empty() || seq.size() > (size_t)kMaxSeqTokens)
        throw std::invalid_argument(std::format("input has {} tokens, allowed are 1 to {}", seq.size(), kMaxSeqTokens));
    for (int32_t t : seq)
        if (t < 0 || (uint32_t)t >= d.vocab) throw std::invalid_argument("token id outside the vocabulary");
}

RopeTable make_rope_table(int head_dim, float base, int n_pos) {
    RopeTable t;
    t.half = head_dim / 2;
    t.cos.resize((size_t)n_pos * t.half);
    t.sin.resize(t.cos.size());
    for (int p = 0; p < n_pos; p++) {
        for (int i = 0; i < t.half; i++) {
            const double theta = (double)p * std::pow((double)base, -2.0 * i / head_dim);
            t.cos[(size_t)p * t.half + i] = (float)std::cos(theta);
            t.sin[(size_t)p * t.half + i] = (float)std::sin(theta);
        }
    }
    return t;
}

}  // namespace tona::qwen3_embed
