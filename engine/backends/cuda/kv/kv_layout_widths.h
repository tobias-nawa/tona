// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The planes of the saved KV rows of the shared sequence layout (host only): what stash_plane_bytes() reports, in the
// order of kv_planes_of() and of the whole stash. The models with their own layout have kv_widths() in their plan.h.
#pragma once
#include <vector>

#include "backends/cuda/kv/kv_plane_widths.h"
#include "backends/cuda/plan.h"

namespace tona::cuda {

inline std::vector<size_t> kv_widths(const SeqLayout& l) {
    return kv_layer_widths(l.n_attn, [&](size_t) { return l.kv_k_one(); }, [&](size_t) { return l.kv_v_one(); });
}

}  // namespace tona::cuda
