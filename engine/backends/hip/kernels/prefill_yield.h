// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Mid-group layer-boundary yield policy for layered prefill (#205). Pure host logic with no HIP dependencies so unit
// tests can cover every safe point, deadline trigger, resume ordinal, and save-size rule without a GPU.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/hip/kernels/prefill_order.h"
#include "core/prefill_yield.h"

namespace tona::gpu {

// True when step i is the last step of layer order[i].first across all chunks of the group.
inline bool pf_layer_done(const std::vector<PfStep>& order, size_t i) {
    const uint32_t l = order[i].first;
    for (size_t q = i + 1; q < order.size(); q++)
        if (order[q].first == l) return false;
    return true;
}

// Safe point to pause a layered prefill group between layers: layer l >= 1 has finished for every chunk (so layers 0
// and 1, embedding, and any PLE layer <= 1 are done and B.e is dead) and at least one layer remains in the group.
inline bool pf_layer_safe_point(const std::vector<PfStep>& order, size_t i, uint32_t nblocks, bool layered) {
    if (!layered || i >= order.size()) return false;
    const uint32_t l = order[i].first;
    return l >= 1 && l + 1 < nblocks && pf_layer_done(order, i);
}

// First MoE ordinal among blocks strictly after `after_layer` (or `n_moe` when no MoE block remains). Used on resume
// after a mid-group yield to re-issue the next two MoE layer prefetches into the freshly borrowed layer buffers.
template <class MoeOrdFn>
uint32_t pf_next_moe_ordinal(uint32_t nblocks, uint32_t after_layer, uint32_t n_moe, MoeOrdFn moe_ordinal) {
    for (uint32_t b = after_layer + 1; b < nblocks; b++) {
        const int ord = moe_ordinal(b);
        if (ord >= 0) return (uint32_t)ord;
    }
    return n_moe;
}

// True when at least one drafter feature-tap layer has already executed by the end of layer `l`.
inline bool pf_has_tapped_features(const std::vector<int64_t>& feat_layers, uint32_t l) {
    return std::any_of(feat_layers.begin(), feat_layers.end(), [l](int64_t fl) { return fl <= (int64_t)l; });
}

// Exact host backup bytes for a group's live per-chunk residuals (Rp) and tapped drafter features (Fp) across a
// mid-layer yield. Copies only the valid tokens of each chunk (the last chunk may be partial).
template <class HasFpFn>
size_t pf_residual_save_bytes(int n_tokens, int chunk, int64_t hcd, int64_t nfeat, bool save_feat, HasFpFn has_fp) {
    if (n_tokens <= 0 || chunk <= 0) return 0;
    const int nsub = (n_tokens + chunk - 1) / chunk;
    size_t total = 0;
    for (int j = 0; j < nsub; j++) {
        const size_t nj = (size_t)std::min(chunk, n_tokens - j * chunk);
        total += nj * (size_t)hcd * sizeof(float);
        if (save_feat && nfeat > 0 && has_fp(j)) total += nj * (size_t)nfeat * sizeof(float);
    }
    return total;
}

// The deadline and cadence state is shared with the other backends: core/prefill_yield.h
using backend::PrefillYieldState;

}  // namespace tona::gpu
