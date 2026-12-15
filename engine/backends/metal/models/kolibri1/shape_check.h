// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation against Metal kolibri1 static kernel limits (no ObjC/Metal headers).
#pragma once

#include <cstdint>
#include <stdexcept>

#include "models/kolibri1/kolibri1.h"

namespace tona::metal::kol {

constexpr uint32_t kKolHeadDim = 128;      // kolibri*.metal: 128-dim NVFP4 packing and attention
constexpr uint32_t kKolMaxGqaGroup = 16;   // kolibri_attn.metal: kolibri_sparse_attn sQ[16 * 136], sM[16], sL[16]
constexpr uint32_t kKolMaxExperts = 1024;  // kolibri.metal: kolibri_route_sig_raw sg_val[32], moe_group* 1024 threads
constexpr uint32_t kKolMinPoolBlock = 2;   // kolibri.metal: n / pblk + 1 <= max_ctx at full context requires pblk >= 2

inline void check_attn_shapes(const Kolibri1Hparams& h) {
    if (h.head_dim != kKolHeadDim) throw std::runtime_error("Metal: kolibri1 attention needs head dim 128");
    if (h.n_head == 0 || h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0)
        throw std::runtime_error("Metal: Q heads not a multiple of KV heads");
    if (h.n_head / h.n_head_kv > kKolMaxGqaGroup) throw std::runtime_error("Metal: kolibri1 GQA group exceeds 16 rows");
}

inline void check_shapes(const Kolibri1Hparams& h) {
    if (h.n_layer == 0 || h.d == 0 || h.d % 4 != 0)
        throw std::runtime_error("Metal: kolibri1 requires positive layer count and hidden dim a multiple of 4");
    check_attn_shapes(h);
    if (h.n_expert == 0 || h.n_expert > kKolMaxExperts)
        throw std::runtime_error("Metal: kolibri1 expert count outside [1, 1024]");
    if (h.n_expert_used == 0 || h.n_expert_used > h.n_expert)
        throw std::runtime_error("Metal: kolibri1 expert_used_count outside [1, n_expert]");
    if (h.window == 0) throw std::runtime_error("Metal: kolibri1 sliding window must be positive");
    if (h.pool_block < kKolMinPoolBlock) throw std::runtime_error("Metal: kolibri1 pool_block must be at least 2");
}

}  // namespace tona::metal::kol
