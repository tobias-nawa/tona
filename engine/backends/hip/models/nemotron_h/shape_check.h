// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation for HIP nemotron_h (Bolt) latent MoE blocks against fixed megakernel limits (no HIP
// headers).
#pragma once

#include <cstdint>
#include <vector>

#include "backends/hip/kernels/mega_invariants.h"
#include "backends/hip/runtime/mega_mailbox_fwd.h"
#include "core/backend_types.h"

namespace tona::gpu {

struct NemotronLatentLayer {
    uint32_t expert_ff = 0;
    uint32_t n_used = 0;
    uint32_t n_expert = 0;
};

// Per-layer latent MoE checks: op_act_relu2 and Q8 matvec require every MoE layer's expert_ff to be a positive
// multiple of 32, and union slots / expert count to fit fixed megakernel capacities.
inline bool nemotron_h_latent_layer_ok(const NemotronLatentLayer& L) {
    if (L.expert_ff == 0 || (L.expert_ff % 32) != 0) return false;
    const uint64_t slots = static_cast<uint64_t>(L.n_used) * static_cast<uint64_t>(backend::BMAX);
    return slots <= static_cast<uint64_t>(kMegaUmax) && L.n_expert <= static_cast<uint32_t>(MEGA_MAX_EXPERTS_WIDE);
}

inline bool nemotron_h_latent_shapes_ok(uint32_t d, uint32_t latent, uint32_t shexp_ff,
                                        const std::vector<NemotronLatentLayer>& moe_layers, uint32_t max_experts) {
    if (d == 0 || (d % 128) != 0) return false;
    const uint32_t lat = latent ? latent : d;
    if ((lat % 128) != 0 || max_experts > static_cast<uint32_t>(MEGA_MAX_EXPERTS_WIDE)) return false;
    if (!moe_layers.empty() && (shexp_ff == 0 || (shexp_ff % 32) != 0)) return false;
    for (const NemotronLatentLayer& L : moe_layers) {
        if (!nemotron_h_latent_layer_ok(L)) return false;
    }
    return true;
}

inline bool nemotron_h_attn_ssm_shapes_ok(uint32_t d, uint32_t head_dim, uint32_t n_head, uint32_t kv,
                                          uint32_t ssm_conv, uint32_t ssm_inner) {
    if (head_dim != 128 || d == 0 || (d % 128) != 0) return false;
    if (kv == 0 || n_head == 0 || (n_head % kv) != 0 || n_head / kv > 16) return false;
    return ssm_conv >= 2 && ssm_inner > 0 && (ssm_inner % 32) == 0;
}

}  // namespace tona::gpu
