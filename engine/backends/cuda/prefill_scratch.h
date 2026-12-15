// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host-side overflow-safe dequantization scratch sizing helpers for CUDA batched prefill engines.
// Has no CUDA runtime headers so it compiles and is unit-tested under ctest -L unit even with -DTONA_BACKEND_CUDA=OFF.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "models/qwen35moe/qwen35moe.h"

namespace tona::cuda {

inline size_t checked_add_size(size_t a, size_t b, const char* ctx) {
    if (b > std::numeric_limits<size_t>::max() - a) {
        throw std::overflow_error(std::string(ctx) + ": scratch size overflow");
    }
    return a + b;
}

inline size_t checked_mul_size(size_t a, size_t b, const char* ctx) {
    if (a > 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw std::overflow_error(std::string(ctx) + ": scratch size overflow");
    }
    return a * b;
}

inline size_t checked_f16_elems(size_t elems, const char* ctx) {
    (void)checked_mul_size(elems, sizeof(uint16_t), ctx);
    return elems;
}

// Worst-case FP16 element count for Qwen3.5 MoE prefill w_f16 dequantization scratch.
// Covers DeltaNet, GQA, MTP eh_proj, router, shared/routed experts, and 4096-row LM head NLL tiles.
inline size_t qwen35_prefill_max_w_elems(const Qwen35Hparams& h) {
    constexpr const char* kCtx = "CUDA qwen35moe prefill";
    const size_t d = static_cast<size_t>(h.d);
    const size_t kd = checked_mul_size(static_cast<size_t>(h.dn_k_heads), static_cast<size_t>(h.dn_head_dim), kCtx);
    const size_t vd = checked_mul_size(static_cast<size_t>(h.dn_v_heads), static_cast<size_t>(h.dn_head_dim), kCtx);
    const size_t ch = checked_add_size(checked_mul_size(2, kd, kCtx), vd, kCtx);
    const size_t aq = checked_mul_size(static_cast<size_t>(h.n_head), static_cast<size_t>(h.head_dim), kCtx);
    const size_t akv = checked_mul_size(static_cast<size_t>(h.n_head_kv), static_cast<size_t>(h.head_dim), kCtx);
    const size_t max_rows =
        std::max({ch, checked_mul_size(2, aq, kCtx), akv, checked_mul_size(2, d, kCtx), static_cast<size_t>(h.shexp_ff),
                  static_cast<size_t>(h.expert_ff), static_cast<size_t>(h.n_expert), size_t{4096}});
    return checked_f16_elems(checked_mul_size(max_rows, d, kCtx), kCtx);
}

}  // namespace tona::cuda
