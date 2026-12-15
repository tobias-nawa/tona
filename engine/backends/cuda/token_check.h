// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host token-ID bounds validation shared across CUDA prefill and MTP entry points.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace tona::cuda {

inline void check_token_id(int32_t tok, uint32_t vocab, const char* ctx) {
    if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) {
        throw std::runtime_error(std::string(ctx) + ": token outside vocabulary");
    }
}

inline void check_token_ids(const int32_t* tokens, int n, uint32_t vocab, const char* ctx) {
    if (n <= 0) return;
    if (!tokens) throw std::runtime_error(std::string(ctx) + ": null token pointer");
    for (int i = 0; i < n; ++i) check_token_id(tokens[i], vocab, ctx);
}

}  // namespace tona::cuda
