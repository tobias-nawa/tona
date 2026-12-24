// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a conversation of nemotron_h holds besides its KV planes: per Mamba-2 block the state and the conv window in
// three copies (live, backup, saved) and the in_proj rows kept for a rollback, and with the DFlash drafter its ring of
// K and V per drafter layer (twice: live and saved) and of the hidden rows. The Metal runner allocates exactly these
// (backends/metal/models/nemotron_h/pass.mm make_state, dflash.mm make_slot) and the setup counts them for a further
// conversation (installer core/setup/unified_second_chat.cpp), from the same functions.
#pragma once

#include <algorithm>
#include <cstdint>

#include "models/nemotron_h/nemotron_h_moe.h"

namespace tona::nemotron_h {

struct SlotFloats {
    uint64_t state = 0, win = 0, keep_zx = 0;  // one Mamba-2 block; state and window in three copies
};

inline SlotFloats slot_floats(const NemotronHparams& h, int bmax) {
    const Mamba2Dims D = h.mamba2();
    return {static_cast<uint64_t>(h.ssm_inner) * h.ssm_state, static_cast<uint64_t>(h.ssm_conv - 1) * D.conv_dim(),
            static_cast<uint64_t>(bmax) * D.in_proj_dim()};
}

// `bmax`: the tokens of a pass (backend::BMAX), which the rollback rows hold.
// The bytes of the state of one conversation (f32) for `n_mamba` Mamba-2 blocks, the planes not counted
inline uint64_t slot_state_bytes(const NemotronHparams& h, uint64_t n_mamba, int bmax) {
    const SlotFloats f = slot_floats(h, bmax);
    return n_mamba * (3 * (f.state + f.win) + f.keep_zx) * sizeof(float);
}

// The DFlash drafter of a conversation: the sliding window of its layers (swa 0: all the context), the rows of a block
struct DflashRing {
    uint64_t layers = 0, n_kv = 0, head_dim = 0, swa = 0, block_size = 0, d = 0, taps = 0;
};

inline constexpr int64_t kDflashBmax = 8;  // tokens of a drafter pass (backends/metal/models/nemotron_h DF_BMAX)

inline uint64_t dflash_slot_bytes(const DflashRing& r, int64_t max_ctx) {
    if (r.layers == 0) return 0;
    const int64_t swa = static_cast<int64_t>(r.swa);
    const int64_t ring_kv = swa > 0 ? (swa >= max_ctx - 2 * kDflashBmax ? max_ctx : swa + 2 * kDflashBmax) : max_ctx;
    const uint64_t kv_layer = static_cast<uint64_t>(ring_kv) * r.n_kv * r.head_dim * sizeof(uint16_t);
    const uint64_t g_ring = (r.block_size + 1) * r.d * sizeof(float);
    // K and V, live and saved, per layer; the ring of the hidden rows twice; the features kept per tap
    return r.layers * 4 * ((kv_layer + 3) / 4 * 4) + 2 * g_ring + kDflashBmax * r.taps * r.d * sizeof(float);
}

}  // namespace tona::nemotron_h
