// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape predicate for CUDA tensor-core Inkling attention (no CUDA or model headers).
#pragma once

namespace tona::cuda {

constexpr int kIkTcD = 128;       // hardcoded head_dim in IkTcSmem and k_ik_attn_tc
constexpr int kIkTcRel = 16;      // hardcoded relative bias rank in IkTcSmem and k_ik_attn_tc
constexpr int kIkTcMaxGroup = 4;  // maximum query heads per KV head dispatched by launch_ik_attention_tc

inline bool ik_attention_tc_shape_ok(int n_head, int n_head_kv, int head_dim, int rel) {
    if (n_head <= 0 || n_head_kv <= 0 || head_dim != kIkTcD || rel != kIkTcRel) return false;
    if (n_head % n_head_kv != 0) return false;
    const int g = n_head / n_head_kv;
    return g >= 1 && g <= kIkTcMaxGroup;
}

}  // namespace tona::cuda
