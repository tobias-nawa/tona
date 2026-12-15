// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation against CUDA qwen3_embed static kernel limits (no CUDA headers).
#pragma once

#include <cstdint>
#include <stdexcept>

#include "models/qwen3_embed/model.h"

namespace tona::qwen3_embed::cu {

constexpr uint32_t kEmbedShapeHeadDim = 128;  // attn.h kAttnHeadDim
constexpr uint32_t kEmbedShapeAttnRows = 64;  // attn.h kAttnRows
constexpr uint32_t kEmbedShapeMaxDim = 4096;  // ops.h k_final __shared__ float y[4096]

inline void check_cuda_embed_shapes(const Dims& dm) {
    if (dm.head_dim != kEmbedShapeHeadDim) throw std::runtime_error("the CUDA path needs head_dim 128");
    if (dm.n_head == 0 || dm.n_head_kv == 0 || (dm.n_head % dm.n_head_kv) != 0)
        throw std::runtime_error("the CUDA path needs positive divisible GQA head counts");
    if (kEmbedShapeAttnRows % (dm.n_head / dm.n_head_kv) != 0)
        throw std::runtime_error("the CUDA path needs a GQA group size that divides 64");
    if (dm.d == 0 || dm.d > kEmbedShapeMaxDim || (dm.d % 128) != 0 || dm.ff == 0 || (dm.ff % 128) != 0)
        throw std::runtime_error("the CUDA path needs positive d <= 4096 and ff multiples of 128");
    if ((dm.q_dim() % 128) != 0 || (dm.kv_dim() % 64) != 0)
        throw std::runtime_error("the CUDA path needs q_dim multiple of 128 and kv_dim multiple of 64");
}

}  // namespace tona::qwen3_embed::cu
