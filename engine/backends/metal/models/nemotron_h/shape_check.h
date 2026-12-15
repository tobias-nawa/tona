// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation against Metal nemotron_h static kernel limits (no ObjC/Metal headers).
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "models/nemotron_h/nemotron_h_moe.h"

namespace tona::metal::nh {

constexpr uint32_t kNhSsmState = 128;     // mamba2.metal / mamba2_ssd.metal: 32 lanes * float4 = 128 state values
constexpr uint32_t kNhSsmConvMin = 2;     // mamba2.metal: m2_conv w[K - 2] requires K >= 2
constexpr uint32_t kNhSsmConvMax = 4;     // mamba2.metal: m2_conv fixed thread-local float w[3]
constexpr uint32_t kNhHeadDim = 128;      // attend_group.metal _plain, attend_prefill_128, attend_flat
constexpr uint32_t kNhMaxGqaGroup = 32;   // Metal 1024 threads/TG cap: 32 * (n_head / n_kv) <= 1024
constexpr uint32_t kNhMaxExperts = 1024;  // mamba2.metal: route_sig key[1024]/chosen[1024], moe_group* 1024 threads

inline void check_mamba2_shapes(const NemotronHparams& h) {
    if (h.ssm_state != kNhSsmState) throw std::runtime_error("Metal: Mamba-2 state size must be 128");
    if (h.ssm_conv < kNhSsmConvMin || h.ssm_conv > kNhSsmConvMax)
        throw std::runtime_error("Metal: Mamba-2 conv kernel must be 2 to 4");
    if (h.ssm_heads == 0 || h.ssm_groups == 0 || h.ssm_inner == 0 || h.ssm_inner % h.ssm_heads != 0)
        throw std::runtime_error("Metal: Mamba-2 head shape");
    if (h.ssm_head_dim() == 0 || h.ssm_head_dim() % 8 != 0 || h.ssm_heads % h.ssm_groups != 0)
        throw std::runtime_error("Metal: Mamba-2 head shape");
}

inline void check_layer_shapes(const NemotronHparams& h, const NemotronLayer& L) {
    if (L.kind == BoltBlockKind::Attention) {
        if (L.n_kv == 0 || h.n_head % L.n_kv != 0)
            throw std::runtime_error("Metal: Q heads not a multiple of the KV heads");
        if (h.n_head / L.n_kv > kNhMaxGqaGroup)
            throw std::runtime_error("Metal: nemotron_h GQA group exceeds 32 simdgroups");
    }
    if (L.kind == BoltBlockKind::Moe) {
        if (L.n_expert == 0 || L.n_expert > kNhMaxExperts)
            throw std::runtime_error("Metal: expert count outside [1, 1024]");
        if (L.n_used == 0 || L.n_used > L.n_expert)
            throw std::runtime_error("Metal: expert_used_count outside [1, n_expert]");
    }
}

inline void check_shapes(const NemotronHparams& h, const std::vector<NemotronLayer>& layers) {
    if (h.n_layer == 0 || h.d == 0)
        throw std::runtime_error("Metal: nemotron_h requires positive layer and hidden dimensions");
    check_mamba2_shapes(h);
    if (h.head_dim != kNhHeadDim) throw std::runtime_error("Metal: nemotron_h attention needs head dim 128");
    if (h.n_head == 0) throw std::runtime_error("Metal: nemotron_h attention head count must be positive");
    if (h.latent == 0) throw std::runtime_error("Metal: nemotron_h without a latent MoE");
    for (const NemotronLayer& L : layers) check_layer_shapes(h, L);
}

}  // namespace tona::metal::nh
