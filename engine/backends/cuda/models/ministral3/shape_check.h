// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation against CUDA mistral3 static kernel limits (no CUDA headers).
#pragma once

#include <cstdint>
#include <stdexcept>

#include "models/ministral3/ministral3.h"

namespace tona::cuda::ministral3 {

constexpr uint32_t kM3MaxHeadDim = 128;  // k_m3_attn_decode_s1 / s2 fixed 128-thread block
constexpr uint32_t kM3MaxRopeDim = 256;  // RoPE pair limit

inline bool m3_q8_aligned(int64_t dim) { return dim >= 32 && (dim % 32) == 0; }

// Float weight types (F32=0, F16=1, BF16=30) read FP32 activations; quantized types require Q8_1 (multiple of 32).
inline bool m3_type_needs_q8(uint32_t type) { return type != 0 && type != 1 && type != 30; }

inline void m3_check_matrix_q8_align(uint32_t type, int64_t in_dim) {
    if (m3_type_needs_q8(type) && !m3_q8_aligned(in_dim))
        throw std::runtime_error("CUDA mistral3: quantized matrix input dim must be a positive multiple of 32");
}

inline void m3_check_shapes(const Mistral3Hparams& h) {
    if (h.n_layer == 0 || h.d == 0 || h.d_ff == 0 || h.vocab == 0)
        throw std::runtime_error("CUDA mistral3: zero model dimension");
    if (h.n_head == 0 || h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0)
        throw std::runtime_error("CUDA mistral3: invalid attention head counts");
    if (h.head_dim == 0 || h.head_dim > kM3MaxHeadDim || (h.head_dim % 2) != 0)
        throw std::runtime_error("CUDA mistral3: head_dim must be even and in [2, 128]");
    if (h.n_rot > kM3MaxRopeDim || h.n_rot > h.head_dim || (h.n_rot % 2) != 0)
        throw std::runtime_error("CUDA mistral3: invalid RoPE n_rot (must be even, <= head_dim, <= 256)");
}

inline void m3_check_weights(const Mistral3Model& m) {
    auto check_t = [](const TensorInfo* t) {
        if (t && !t->dims.empty()) m3_check_matrix_q8_align(t->type, static_cast<int64_t>(t->dims[0]));
    };
    check_t(m.output());
    for (const Mistral3Layer& L : m.layers()) {
        check_t(L.attn_q);
        check_t(L.attn_k);
        check_t(L.attn_v);
        check_t(L.attn_output);
        check_t(L.ffn_gate);
        check_t(L.ffn_up);
        check_t(L.ffn_down);
    }
}

}  // namespace tona::cuda::ministral3
