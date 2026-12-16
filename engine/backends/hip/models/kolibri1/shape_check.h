// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation for HIP Kolibri 1.1 against fixed megakernel and prefill limits (no HIP headers).
#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>

#include "backends/hip/kernels/mega_invariants.h"
#include "backends/hip/runtime/mega_mailbox_fwd.h"
#include "core/backend_types.h"
#include "models/kolibri1/kolibri1.h"

namespace tona::gpu {

// Core hidden and FFN alignment assumptions of the Kolibri 1.1 kernels (head_dim == 128, d % 128 == 0, FFN % 32 == 0).
inline bool kolibri1_ff_dims_ok(const Kolibri1Hparams& h) {
    if (h.n_layer == 0 || h.head_dim != 128 || h.d == 0 || (h.d % 128) != 0) return false;
    if ((h.n_dense > 0 && h.dense_ff == 0) || (h.dense_ff % 32) != 0) return false;
    return h.expert_ff > 0 && (h.expert_ff % 32) == 0 && h.shexp_ff > 0 && (h.shexp_ff % 32) == 0;
}

// Attention head and MoE union bounds (GQA <= 16, MoE union <= MEGA_UMAX, experts <= MEGA_MAX_EXPERTS_WIDE).
inline bool kolibri1_attn_moe_ok(const Kolibri1Hparams& h, uint32_t max_experts) {
    if (h.n_head == 0 || h.n_head_kv == 0 || (h.n_head % h.n_head_kv) != 0 || h.n_head / h.n_head_kv > 16) return false;
    const uint64_t exp_slots = static_cast<uint64_t>(h.n_expert_used) * static_cast<uint64_t>(backend::BMAX);
    return exp_slots <= static_cast<uint64_t>(kMegaUmax) && max_experts <= static_cast<uint32_t>(MEGA_MAX_EXPERTS_WIDE);
}

// Sparse indexer and sliding-window bounds: pool_block in [2, INT32_MAX - BMAX] keeps raw_k0 ring size
// (pool_block + BMAX) in int32 and guarantees n_blk = n / pool_block + 1 <= max_ctx so Stage-1 block scoring fits
// in the max_ctx-strided score row without writing sc[max_ctx] out of bounds.
inline bool kolibri1_indexer_ok(const Kolibri1Hparams& h) {
    if (h.pool_block < 2 || h.pool_block > static_cast<uint32_t>(INT32_MAX - backend::BMAX)) return false;
    if (h.pool_blocks == 0 || h.index_topk == 0) return false;
    const uint64_t pool_keys = static_cast<uint64_t>(h.pool_blocks) * static_cast<uint64_t>(h.pool_block);
    if (pool_keys > static_cast<uint64_t>(INT32_MAX)) return false;
    if (h.window == 0 || h.window > static_cast<uint32_t>(INT32_MAX - backend::BMAX)) return false;
    const uint64_t topk_cells =
        static_cast<uint64_t>(h.index_topk) + Kolibri1Hparams::N_SINK + Kolibri1Hparams::N_RECENT;
    return topk_cells <= static_cast<uint64_t>(kMegaMaxCells);
}

inline bool kolibri1_shapes_ok(const Kolibri1Hparams& h, uint32_t max_experts) {
    return kolibri1_ff_dims_ok(h) && kolibri1_attn_moe_ok(h, max_experts) && kolibri1_indexer_ok(h);
}

// Score row capacity in floats: covers both per-token scores [0..max_ctx) and Stage-1 pool block scores
// [0..max_ctx / pool_block]. With pool_block >= 2 this equals max_ctx for every max_ctx >= 1.
inline int64_t kolibri1_scores_stride(int64_t max_ctx, uint32_t pool_block) {
    if (max_ctx <= 0 || pool_block == 0) return std::max<int64_t>(max_ctx, 0);
    return std::max<int64_t>(max_ctx, max_ctx / static_cast<int64_t>(pool_block) + 1);
}

// ExtraQuants::kKolibri quant types (IQ2_XXS=16, IQ2_XS=17, IQ1_S=19, IQ1_M=29) requiring kolibri1_iq_kernels().
inline constexpr bool kolibri1_is_iq_extra_type(uint32_t type) {
    return type == 16 || type == 17 || type == 19 || type == 29;
}

// Scan every tensor in the GGUF (not only routed experts) so non-expert IQ1/IQ2 tensors select kolibri1_iq_kernels().
inline bool kolibri1_uses_iq_extra(const std::vector<TensorInfo>& tensors) {
    for (const TensorInfo& t : tensors) {
        if (kolibri1_is_iq_extra_type(t.type)) return true;
    }
    return false;
}

}  // namespace tona::gpu
