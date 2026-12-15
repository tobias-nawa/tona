// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation against Metal qwen35moe static kernel limits (no ObjC/Metal headers).
#pragma once

#include <cstdint>
#include <stdexcept>

#include "models/qwen35moe/qwen35moe.h"

namespace tona::metal::q35 {

constexpr uint32_t kQ35DnHeadDim = 128;    // deltanet.metal: 128-wide DeltaNet state and head vectors
constexpr uint32_t kQ35DnConvMin = 2;      // deltanet.metal: wr[K - 2] requires K >= 2
constexpr uint32_t kQ35DnConvMax = 4;      // deltanet.metal: fixed thread-local float wr[3], ww[4]
constexpr uint32_t kQ35MaxExperts = 1024;  // moe.metal: route p[1024]/chosen[1024], moe_group* 1024 threads
constexpr uint32_t kQ35HeadDim = 256;      // attend_group.metal TWO=true, attend_prefill_256_g, attend_t
constexpr uint32_t kQ35MaxGqaGroup = 32;   // Metal 1024 threads/TG cap: 32 * (n_head / n_head_kv) <= 1024

inline void check_deltanet_shapes(const Qwen35Hparams& h) {
    if (h.dn_head_dim != kQ35DnHeadDim) throw std::runtime_error("Metal: DeltaNet head dim must be 128");
    if (h.dn_conv < kQ35DnConvMin || h.dn_conv > kQ35DnConvMax)
        throw std::runtime_error("Metal: DeltaNet conv kernel must be 2 to 4");
    if (h.dn_k_heads == 0 || h.dn_v_heads == 0)
        throw std::runtime_error("Metal: DeltaNet head counts must be positive");
}

inline void check_attn_shapes(const Qwen35Hparams& h) {
    if (h.head_dim != kQ35HeadDim) throw std::runtime_error("Metal: qwen35moe attention needs head dim 256");
    if (h.n_head == 0 || h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0)
        throw std::runtime_error("Metal: Q heads not a multiple of the KV heads");
    if (h.n_head / h.n_head_kv > kQ35MaxGqaGroup)
        throw std::runtime_error("Metal: qwen35moe GQA group exceeds 32 simdgroups");
    if (h.rope_dims == 0 || h.rope_dims % 2 != 0 || h.rope_dims > h.head_dim)
        throw std::runtime_error("Metal: qwen35moe invalid RoPE dimension count");
}

inline void check_shapes(const Qwen35Hparams& h) {
    if (h.n_layer == 0 || h.d == 0 || h.full_attn_interval == 0)
        throw std::runtime_error("Metal: qwen35moe requires positive layer, hidden, and interval counts");
    check_deltanet_shapes(h);
    check_attn_shapes(h);
    if (h.n_expert == 0 || h.n_expert > kQ35MaxExperts)
        throw std::runtime_error("Metal: expert count outside [1, 1024]");
    if (h.n_expert_used == 0 || h.n_expert_used > h.n_expert)
        throw std::runtime_error("Metal: expert_used_count outside [1, n_expert]");
}

}  // namespace tona::metal::q35
