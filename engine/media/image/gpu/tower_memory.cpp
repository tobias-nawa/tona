// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/image/gpu/tower_memory.h"

#include <algorithm>

namespace tona::vision {

namespace {

int64_t bytes_of(const TensorInfo* t) { return t ? int64_t(t->bytes) : 0; }
int64_t f32_bytes(const TensorInfo* t) { return t ? int64_t(t->elements()) * 4 : 0; }

int64_t layer_matrices(const TowerLayer& l) {
    return bytes_of(l.qkv_w) + bytes_of(l.q_w) + bytes_of(l.k_w) + bytes_of(l.v_w) + bytes_of(l.out_w) +
           bytes_of(l.gate_w) + bytes_of(l.up_w) + bytes_of(l.down_w);
}

int64_t workspace_bytes(const Mmproj& tower, int max_tokens) {
    if (max_tokens <= 0) return 0;
    const TowerDims& d = tower.dims();
    const int64_t E = d.n_embd, F = d.n_ff, D = d.proj_dim;
    const int64_t patches = 4ll * max_tokens;
    switch (d.kind) {
        case ProjectorKind::Qwen3VlMerger:
            return patches * (6 * E + F) * 4 + patches * 8 + int64_t(max_tokens) * D * 4;
        case ProjectorKind::Inkling2v: {
            const int64_t n_seq = patches + 1;
            return n_seq * (6 * E + F) * 4 + n_seq * 8 + int64_t(max_tokens) * D * 4;
        }
        case ProjectorKind::Pixtral:
            return patches * (6 * E + 2 * F) * 4 + patches * 8 + 3ll * max_tokens * D * 4;
        case ProjectorKind::NemotronOmni: {
            const int64_t n_seq = patches + d.n_registers;
            const int64_t inter = tower.mm_mlp1_w ? int64_t(tower.mm_mlp1_w->dims[1]) : 0;
            return n_seq * (6 * E + F) * 4 + int64_t(max_tokens) * (inter + D) * 4;
        }
    }
    return 0;
}

}  // namespace

TowerVram tower_vram(const Mmproj& tower, int max_tokens, bool resident) {
    TowerVram v;
    v.lendable = !resident;
    int64_t widest = 0;
    for (const TowerLayer& l : tower.layers()) {
        widest = std::max(widest, layer_matrices(l));
        if (resident) v.weights += layer_matrices(l);
        for (const TensorInfo* t : {l.ln1_w, l.ln1_b, l.qkv_b, l.q_b, l.k_b, l.v_b, l.out_b, l.ls1_w, l.ln2_w, l.ln2_b,
                                    l.up_b, l.down_b, l.ls2_w})
            v.params += f32_bytes(t);
    }
    if (!resident) v.weights += widest;
    for (const TensorInfo* t :
         {tower.mm0_w, tower.mm1_w, tower.mm2_w, tower.mm_patch_merger, tower.mm_mlp1_w, tower.mm_mlp3_w})
        v.weights += bytes_of(t);
    for (const TensorInfo* t : {tower.pre_ln_w, tower.pre_ln_b, tower.post_ln_w, tower.post_ln_b, tower.mm_input_norm,
                                tower.img_break, tower.mm0_b, tower.mm1_b, tower.mm2_b, tower.mm_mlp0_w})
        v.params += f32_bytes(t);
    v.workspace = workspace_bytes(tower, max_tokens);
    return v;
}

}  // namespace tona::vision
