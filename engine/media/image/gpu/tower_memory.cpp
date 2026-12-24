// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/image/gpu/tower_memory.h"

#include <algorithm>

namespace tona::vision {

namespace {

int64_t bytes_of(const TensorInfo* t) { return t ? int64_t(t->bytes) : 0; }
int64_t f32_bytes(const TensorInfo* t) { return t ? int64_t(t->elements()) * 4 : 0; }

int64_t layer_matrices(const TowerLayer& l) {
    return bytes_of(l.qkv_w) + bytes_of(l.out_w) + bytes_of(l.up_w) + bytes_of(l.down_w);
}

}  // namespace

TowerVram tower_vram(const Mmproj& tower, int max_tokens, bool resident) {
    TowerVram v;
    v.lendable = !resident;
    int64_t widest = 0;
    for (const TowerLayer& l : tower.layers()) {
        widest = std::max(widest, layer_matrices(l));
        if (resident) v.weights += layer_matrices(l);
        for (const TensorInfo* t : {l.ln1_w, l.ln1_b, l.qkv_b, l.out_b, l.ln2_w, l.ln2_b, l.up_b, l.down_b})
            v.params += f32_bytes(t);
    }
    if (!resident) v.weights += widest;
    v.weights += bytes_of(tower.mm0_w) + bytes_of(tower.mm2_w);
    for (const TensorInfo* t : {tower.post_ln_w, tower.post_ln_b, tower.mm0_b, tower.mm2_b}) v.params += f32_bytes(t);
    const TowerDims& d = tower.dims();
    const int64_t patches = 4ll * std::max(max_tokens, 0);
    v.workspace = patches * (6ll * d.n_embd + d.n_ff) * 4 + patches * 8 + int64_t(max_tokens) * d.proj_dim * 4;
    return v;
}

}  // namespace tona::vision
