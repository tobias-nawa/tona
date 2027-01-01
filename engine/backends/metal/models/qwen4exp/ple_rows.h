// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Qwen4Exp PLE n-gram row index helpers for the Metal backend (models/qwen4exp/ple.h).
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "models/qwen4exp/ple.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::metal {

// Rows of the n-gram table for the token tokens[size - 1], one per head (models/qwen4exp/ple.h)
inline std::vector<int32_t> ple_rows(const Hparams& h, const int32_t* tokens, size_t size) {
    std::vector<int32_t> rows(h.ple_heads);
    tona::ple::rows_at(h, tokens, (int64_t)size - 1, rows.data());
    return rows;
}

inline std::vector<int32_t> ple_rows(const Hparams& h, const std::vector<int32_t>& tokens) {
    return ple_rows(h, tokens.data(), tokens.size());
}

}  // namespace tona::metal
