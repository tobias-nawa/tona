// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The buffers HIP Mega allocates per gated DeltaNet layer for one conversation, in floats: the recurrent state, the
// conv window with the rows of one pass, and the rows kept for a rollback of the last pass. The Ornith and the Coder
// allocate from this list (backends/hip/models/*/layer*.cpp), and the setup sums it for a further conversation.
#pragma once

#include <cstdint>

namespace tona {

// The kernels read the state of one value head as 128 x 128
inline constexpr uint64_t kHipDeltaNetHeadDim = 128;

struct HipDeltaNetFloats {
    uint64_t state = 0, ring = 0, pend_d = 0, pend_a = 0, pend_k = 0;

    uint64_t total() const { return state + ring + pend_d + pend_a + pend_k; }
};

// `v_heads`, `conv` (window length), `k_dim`, `v_dim` (key and value width over all heads), `bmax` (tokens per pass)
inline HipDeltaNetFloats hip_deltanet_floats(uint64_t v_heads, uint64_t conv, uint64_t k_dim, uint64_t v_dim,
                                             uint64_t bmax) {
    const uint64_t ch = 2 * k_dim + v_dim;
    return {v_heads * kHipDeltaNetHeadDim * kHipDeltaNetHeadDim, (conv - 1 + bmax) * ch, 2 * bmax * v_dim,
            2 * bmax * v_heads, 2 * bmax * k_dim};
}

}  // namespace tona
