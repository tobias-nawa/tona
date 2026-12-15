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

}  // namespace tona::cuda::ministral3
