// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation against Metal qwen4exp static kernel limits (no ObjC/Metal headers).
#pragma once

#include <cstdint>
#include <stdexcept>

#include "backends/metal/kernels/params.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::metal {

constexpr uint32_t kQ4DnHeadDim = 128;    // deltanet.metal: 128-wide DeltaNet state and head vectors
constexpr uint32_t kQ4DnConvMin = 2;      // deltanet.metal: wr[K - 2] requires K >= 2
constexpr uint32_t kQ4DnConvMax = 4;      // deltanet.metal: fixed thread-local float wr[3], ww[4]
constexpr uint32_t kQ4MaxExperts = 1024;  // moe.metal: route p[1024]/chosen[1024], moe_group* 1024 threads
constexpr uint32_t kQ4MaxIdxDim = 512;    // qsa.metal: idx_pool threadgroup float v[512]

struct Qwen4MtpShape {
    uint32_t n_expert = 0;
    uint32_t n_used = 0;
    float rope_base = 0.0f;
};

inline void check_qwen4exp_deltanet(const Hparams& h) {
    if (h.dn_head_dim != kQ4DnHeadDim) throw std::runtime_error("Metal: DeltaNet head dim must be 128");
    if (h.dn_conv < kQ4DnConvMin || h.dn_conv > kQ4DnConvMax)
        throw std::runtime_error("Metal: DeltaNet conv kernel must be 2 to 4");
    if (h.dn_k_heads == 0 || h.dn_v_heads == 0)
        throw std::runtime_error("Metal: DeltaNet head counts must be positive");
}

inline void check_qwen4exp_indexer(const Hparams& h) {
    if (h.idx_dim == 0 || h.idx_dim > kQ4MaxIdxDim || h.idx_dim % 8 != 0)
        throw std::runtime_error("Metal: indexer dim must be a multiple of 8 in [8, 512]");
    if (h.idx_block == 0) throw std::runtime_error("Metal: indexer block size must be positive");
    if (h.idx_top_k < h.idx_block) throw std::runtime_error("Metal: indexer top_k must cover at least one block");
    if (h.rope_dims == 0 || h.rope_dims % 2 != 0 || h.rope_dims > h.idx_dim || h.rope_dims > h.head_dim)
        throw std::runtime_error("Metal: invalid RoPE dimension count");
    const uint64_t cell_cap = static_cast<uint64_t>(h.idx_top_k / h.idx_block) * h.idx_block + h.idx_block;
    if (cell_cap > ATTN_MAX_CELLS) throw std::runtime_error("Metal: more indexer cells than attend_part() holds");
}

inline void check_qwen4exp_qsa(const Hparams& h) {
    if (h.n_head == 0 || h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0)
        throw std::runtime_error("Metal: Q heads not a multiple of KV heads");
    if (h.head_dim == 0 || h.head_dim % 128 != 0)
        throw std::runtime_error("Metal: attend_part needs head_dim a positive multiple of 128");
    check_qwen4exp_indexer(h);
}

inline void check_qwen4exp_shapes(const Hparams& h) {
    if (h.n_layer == 0 || h.d == 0 || h.n_hc == 0 || h.full_attn_interval == 0)
        throw std::runtime_error("Metal: qwen4exp requires positive layer, hidden, stream, and interval counts");
    check_qwen4exp_deltanet(h);
    check_qwen4exp_qsa(h);
    if (h.n_expert == 0 || h.n_expert > kQ4MaxExperts)
        throw std::runtime_error("Metal: expert count outside [1, 1024]");
    if (h.n_expert_used == 0 || h.n_expert_used > h.n_expert)
        throw std::runtime_error("Metal: expert_used_count outside [1, n_expert]");
    if (static_cast<uint64_t>(h.ple_heads) * h.ple_dim > h.d)
        throw std::runtime_error("Metal: n-gram embedding wider than d");
}

inline void check_qwen4exp_mtp_shapes(const Hparams& h, const Qwen4MtpShape& m) {
    if (m.n_expert == 0 || m.n_expert > kQ4MaxExperts)
        throw std::runtime_error("Metal: MTP expert count outside [1, 1024]");
    if (m.n_used == 0 || m.n_used > m.n_expert)
        throw std::runtime_error("Metal: MTP expert_used_count outside [1, n_expert]");
    if (m.n_used != h.n_expert_used) throw std::runtime_error("Metal: the MTP head routes to another expert count");
    if (m.rope_base != h.rope_base) throw std::runtime_error("Metal: the MTP head has another RoPE base");
}

}  // namespace tona::metal
