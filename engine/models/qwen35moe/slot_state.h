// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a conversation of qwen35moe holds besides its KV planes, in floats per DeltaNet layer: the recurrent state and
// the conv window in three copies (live, backup, saved) and the rows kept for a rollback of the last pass. The Metal
// runner allocates exactly these (backends/metal/models/qwen35moe/pass.mm make_state) and the setup counts them for a
// further conversation (installer core/setup/unified_second_chat.cpp), from the same function.
#pragma once

#include <cstdint>

#include "models/deltanet_hip_state.h"
#include "models/qwen35moe/qwen35moe.h"

namespace tona::qwen35moe {

// The state of the DeltaNet kernels is head_dim x head_dim per value head; the kernels read it as 128 x 128
inline constexpr uint64_t kDeltaNetStateDim = 128;

// The KV planes hold this many cells more than the context: the prefill tiles read K and V in windows of 8 cells
inline constexpr int64_t kPlaneSlackCells = 8;

struct SlotFloats {
    uint64_t state = 0, win = 0;  // one copy of one layer; three copies are held
    uint64_t keep_qkv = 0, keep_alpha = 0, keep_beta = 0;
};

inline SlotFloats slot_floats(const Qwen35Hparams& h, int bmax) {
    const DeltaNetDims D = h.deltanet();
    const uint64_t ch = 2 * D.k_dim() + D.v_dim();
    return {static_cast<uint64_t>(h.dn_v_heads) * kDeltaNetStateDim * kDeltaNetStateDim,
            static_cast<uint64_t>(h.dn_conv - 1) * ch, static_cast<uint64_t>(bmax) * ch,
            static_cast<uint64_t>(bmax) * h.dn_v_heads, static_cast<uint64_t>(bmax) * h.dn_v_heads};
}

// `bmax`: the tokens of a pass (backend::BMAX), which the rollback rows hold.
// The bytes of the state of one conversation (f32), the planes not counted
inline uint64_t slot_state_bytes(const Qwen35Hparams& h, int bmax) {
    uint64_t layers = 0;
    for (uint32_t l = 0; l < h.n_layer; l++) layers += !h.is_attn(l);
    const SlotFloats f = slot_floats(h, bmax);
    return layers * (3 * (f.state + f.win) + f.keep_qkv + f.keep_alpha + f.keep_beta) * sizeof(float);
}

// All state buffers of one conversation on HIP in bytes (models/deltanet_hip_state.h per DeltaNet layer); `mtp`: the
// head's hidden row is held too
inline uint64_t hip_slot_state_bytes(const Qwen35Hparams& h, int bmax, bool mtp) {
    uint64_t layers = 0;
    for (uint32_t l = 0; l < h.n_layer; l++) layers += !h.is_attn(l);
    const DeltaNetDims D = h.deltanet();
    const HipDeltaNetFloats f = hip_deltanet_floats(h.dn_v_heads, h.dn_conv, D.k_dim(), D.v_dim(), bmax);
    return (layers * f.total() + (mtp ? h.d : 0)) * sizeof(float);
}

}  // namespace tona::qwen35moe
