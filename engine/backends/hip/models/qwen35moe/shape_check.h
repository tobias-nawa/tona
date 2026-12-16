// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation for HIP qwen35moe (Ornith) against fixed megakernel limits (no HIP headers).
#pragma once

#include <cstdint>

#include "backends/hip/kernels/mega_invariants.h"
#include "backends/hip/runtime/mega_mailbox_fwd.h"
#include "core/backend_types.h"
#include "models/qwen35moe/qwen35moe.h"

namespace tona::gpu {

// Hidden and MoE FFN alignment assumptions of the qwen35moe megakernel (d % 128 == 0, expert_ff/shexp_ff % 32 == 0).
inline bool qwen35moe_ff_dims_ok(const Qwen35Hparams& h) {
    if (h.d == 0 || (h.d % 128) != 0) return false;
    if (h.expert_ff == 0 || (h.expert_ff % 32) != 0) return false;
    return h.shexp_ff > 0 && (h.shexp_ff % 32) == 0;
}

// Fixed kernel assumptions for DeltaNet, gated attention, and MoE union bounds.
inline bool qwen35moe_shapes_ok(const Qwen35Hparams& h, uint32_t max_experts) {
    if (h.dn_head_dim != kMegaDnHeadDim || h.head_dim != 256 || h.rope_dims != 64 || h.dn_conv < 2) return false;
    if (!qwen35moe_ff_dims_ok(h)) return false;
    if (h.n_head == 0 || h.n_head_kv == 0 || (h.n_head % h.n_head_kv) != 0 || h.n_head / h.n_head_kv > 16) return false;
    const uint64_t exp_slots = static_cast<uint64_t>(h.n_expert_used) * static_cast<uint64_t>(backend::BMAX);
    return exp_slots <= static_cast<uint64_t>(kMegaUmax) && max_experts <= static_cast<uint32_t>(MEGA_MAX_EXPERTS);
}

}  // namespace tona::gpu
