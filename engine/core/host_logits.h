// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host-side numbers of a logit row that every backend needs the same way.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/image_rows.h"

namespace tona::backend {

// -log p of token next in a row of n logits: maximum, sum of exp in double, log. Used per prompt token of a
// perplexity run and by the checks, not per decoded token. A target outside the row throws: the caller reads the
// next token of a chunk before that chunk's own validation has run.
inline double neg_log_p(const float* lg, size_t n, int32_t next) {
    if (next < 0 || static_cast<size_t>(next) >= n) throw std::out_of_range("neg_log_p: token outside the vocabulary");
    const float mx = *std::max_element(lg, lg + n);
    double sum = 0;
    for (size_t i = 0; i < n; i++) sum += std::exp((double)lg[i] - mx);
    return std::log(sum) + mx - lg[next];
}

// Validates all n prompt ids before the first chunk of a perplexity prefill: the NLL of a chunk's last row reads the
// first id of the next chunk, which per-chunk validation has not reached yet. allow_virtual admits image ids
// (kVirtualIdBase and up) for models that read rows for them; such a target has no logit row, so NLL skips it.
inline void check_prompt_ids(const int32_t* tokens, int n, size_t vocab, bool allow_virtual, const char* ctx) {
    if (n <= 0) return;
    if (!tokens) throw std::runtime_error(std::string(ctx) + ": null token pointer");
    for (int i = 0; i < n; i++) {
        const int32_t id = tokens[i];
        if (allow_virtual && is_virtual_token(id)) continue;
        if (id < 0 || static_cast<size_t>(id) >= vocab)
            throw std::runtime_error(std::string(ctx) + ": token outside the vocabulary");
    }
}

}  // namespace tona::backend
