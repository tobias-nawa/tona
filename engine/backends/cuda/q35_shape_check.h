// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation against CUDA qwen35moe static kernel limits (no CUDA headers).
#pragma once

#include <cstdint>
#include <stdexcept>

#include "models/qwen35moe/qwen35moe.h"

namespace tona::cuda {

constexpr uint32_t kQ35MaxExperts = 512;    // ops.h k_router_topk float vals[16] * 32 warp lanes
constexpr uint32_t kQ35MaxExpertUsed = 32;  // ops.h k_router_topk lane == k (32 warp lanes)
constexpr uint32_t kQ35MaxHeadDim = 256;    // ops.h k_attn_prep_q / k_attn_prep_kv __shared__ float s_x[256]
constexpr uint32_t kQ35MinDnConv = 2;       // ops.h / prefill_fast.h km1 = k_size - 1 >= 1
constexpr uint32_t kQ35MaxDnConv = 8;       // prefill_fast.h float wc[8], win[7], s[7]; ops.h float s[7]

inline void q35_check_router_shapes(const Qwen35Hparams& h) {
    if (h.n_expert == 0 || h.n_expert > kQ35MaxExperts)
        throw std::runtime_error("CUDA qwen35moe: n_expert must be in [1, 512]");
    if (h.n_expert_used == 0 || h.n_expert_used > kQ35MaxExpertUsed || h.n_expert_used > h.n_expert)
        throw std::runtime_error("CUDA qwen35moe: n_expert_used must be in [1, min(32, n_expert)]");
}

inline void q35_check_attn_dn_shapes(const Qwen35Hparams& h) {
    if (h.n_layer == 0 || h.d == 0) throw std::runtime_error("CUDA qwen35moe: n_layer and hidden dim must be positive");
    if (h.n_head == 0 || h.n_head_kv == 0 || (h.n_head % h.n_head_kv) != 0)
        throw std::runtime_error("CUDA qwen35moe: invalid attention head counts");
    if (h.head_dim == 0 || h.head_dim > kQ35MaxHeadDim)
        throw std::runtime_error("CUDA qwen35moe: head_dim must be in [1, 256]");
    if (h.rope_dims > h.head_dim || (h.rope_dims % 2) != 0)
        throw std::runtime_error("CUDA qwen35moe: rope_dims must be even and <= head_dim");
    if (h.dn_conv < kQ35MinDnConv || h.dn_conv > kQ35MaxDnConv)
        throw std::runtime_error("CUDA qwen35moe: dn_conv must be in [2, 8]");
}

inline void q35_check_shapes(const Qwen35Hparams& h) {
    q35_check_router_shapes(h);
    q35_check_attn_dn_shapes(h);
}

}  // namespace tona::cuda
