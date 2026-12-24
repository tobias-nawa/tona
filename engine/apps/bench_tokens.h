// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The tokens tona-bench feeds and picks. The LM head can have more rows than the tokenizer has tokens (Inkling 2 Mini:
// 201,024 rows, 200,058 tokens): those rows are padding, not tokens, and a backend refuses them as input. So the
// prompt spreads over the tokenizer's tokens and a decode pick looks at those rows only; the row width stays the
// stride of the logits.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tona::bench {

struct Vocab {
    size_t row = 0;     // logits per token (the LM head's rows)
    size_t tokens = 0;  // ids that are tokens: [0, tokens)
};

inline Vocab vocab_of(size_t head_rows, size_t tokenizer_tokens) {
    return {head_rows, std::min(head_rows, tokenizer_tokens)};
}

// A fixed spread over the tokens, the same in every round
inline std::vector<int32_t> prompt(int n, const Vocab& v) {
    std::vector<int32_t> p(n);
    for (int i = 0; i < n; i++) p[i] = (int32_t)((uint64_t)(i + 1) * 2654435761u % v.tokens);
    return p;
}

// The most likely token of one row of logits
inline int32_t pick(const float* row, const Vocab& v) { return (int32_t)(std::max_element(row, row + v.tokens) - row); }

}  // namespace tona::bench
