// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Mixed text and virtual image row embedding helper for Metal passes on unified memory.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "core/image_rows.h"
#include "gguf/gguf.h"
#include "gguf/quant.h"

namespace tona::metal {

struct EmbedImageCfg {
    const TensorInfo* tok_embd = nullptr;
    uint32_t vocab = 0;
    uint32_t d = 0;
    const float* tok_norm = nullptr;  // Inkling tok_embd_norm: applied only to non-virtual text rows
    float rms_eps = 0.0f;
};

inline bool has_virtual_tokens(const int32_t* tokens, int n) {
    return tokens && std::any_of(tokens, tokens + n, backend::is_virtual_token);
}

inline void apply_row_rms_norm(float* row, uint32_t d, const float* weight, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < d; ++i) ss += static_cast<double>(row[i]) * row[i];
    const float scale = 1.0f / std::sqrt(static_cast<float>(ss / d) + eps);
    for (uint32_t i = 0; i < d; ++i) row[i] = row[i] * scale * weight[i];
}

// Writes dst[0..n * cfg.d) directly in unified memory: virtual ids copy from rows (bypassing tok_norm), while
// vocabulary ids dequantize from tok_embd and apply optional tok_norm.
inline void fill_mixed_embeddings(const EmbedImageCfg& cfg, const int32_t* tokens, int n,
                                  const backend::ImageRows* rows, float* dst) {
    const TensorInfo& te = *cfg.tok_embd;
    for (int t = 0; t < n; ++t) {
        float* out = dst + static_cast<size_t>(t) * cfg.d;
        if (backend::is_virtual_token(tokens[t])) {
            std::memcpy(out, backend::image_row(rows, tokens[t]), static_cast<size_t>(cfg.d) * sizeof(float));
            continue;
        }
        if (tokens[t] < 0 || static_cast<uint64_t>(tokens[t]) >= cfg.vocab)
            throw std::out_of_range("Metal: token outside vocabulary");
        dequantize_rows(te.type, te.data, tokens[t], 1, cfg.d, out);
        if (cfg.tok_norm) apply_row_rms_norm(out, cfg.d, cfg.tok_norm, cfg.rms_eps);
    }
}

}  // namespace tona::metal
