// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation against Metal mistral3 static kernel limits (no ObjC/Metal headers).
#pragma once

#include <cstdint>
#include <stdexcept>

#include "models/ministral3/ministral3.h"

namespace tona::metal::m3 {

constexpr uint32_t kM3HeadDim = 128;     // attend_group.metal _plain, attend_prefill_128[_g4]
constexpr uint32_t kM3MaxGqaGroup = 32;  // Metal 1024 threads/TG cap: 32 * (n_head / n_head_kv) <= 1024

inline void check_shapes(const Mistral3Hparams& h) {
    if (h.n_layer == 0 || h.d == 0 || h.d_ff == 0 || h.vocab == 0)
        throw std::runtime_error("Metal: mistral3 zero model dimension");
    if (h.head_dim != kM3HeadDim) throw std::runtime_error("Metal: mistral3 attention needs head dim 128");
    if (h.n_head == 0 || h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0)
        throw std::runtime_error("Metal: Q heads not a multiple of KV heads");
    if (h.n_head / h.n_head_kv > kM3MaxGqaGroup)
        throw std::runtime_error("Metal: mistral3 GQA group exceeds 32 simdgroups");
    if (h.n_rot == 0 || h.n_rot > h.head_dim || h.n_rot % 2 != 0)
        throw std::runtime_error("Metal: mistral3 invalid RoPE dimension count");
}

}  // namespace tona::metal::m3
