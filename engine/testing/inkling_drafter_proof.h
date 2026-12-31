// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The drafts of an Inkling chat do not depend on the other chat: the target features of a pass that its next draft()
// injects belong to the chat that ran the pass, also when the other chat runs a pass in between (#1638). The same check
// for the HIP and the CUDA backend; needs the real Inkling model and its drafter.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "core/backend.h"
#include "testing/inkling_slots_proof.h"

namespace tona::testing {

using Drafts = std::vector<std::vector<int32_t>>;

// Chat `slot` decodes `n` tokens; after each commit the other chat runs one pass first when `between`
inline Drafts drafts_of(tona::backend::Backend& bk, int slot, size_t vocab, size_t d, int n, bool between) {
    const std::vector<int32_t> pa = tokens_of(96, 7, vocab), pb = tokens_of(96, 11, vocab);
    std::vector<float> emb(4 * d);
    for (size_t i = 0; i < emb.size(); i++) emb[i] = 0.1f * std::sin(0.01f * (float)i);
    for (int s : {0, 1}) {
        bk.use_slot(s);
        bk.reset();
        if (s == slot || between) {
            bk.kv_reserve(128);
            bk.prefill((s == 0 ? pa : pb).data(), 96, nullptr);
        }
    }
    Drafts out;
    int32_t tok = 3, other = 5;
    for (int k = 0; k < n; k++) {
        bk.use_slot(slot);
        bk.kv_reserve(100 + k);
        (void)bk.forward(&tok, 1);
        bk.commit(1);
        if (between) {
            bk.use_slot(1 - slot);
            bk.kv_reserve(100 + k);
            (void)bk.forward(&other, 1);
            bk.commit(1);
            bk.draft(1, nullptr, 0);
            bk.use_slot(slot);
        }
        bk.set_draft_anchor(tok);
        bk.draft(1, emb.data(), 4);
        std::vector<int32_t> t;
        std::vector<float> p;
        if (bk.draft_lilicorr_result(t, p)) out.push_back(t);
        tok = (tok * 7 + 11) % (int32_t)vocab, other = (other * 5 + 3) % (int32_t)vocab;
    }
    return out;
}

// bk: a backend with the drafter loaded and two slots; vocab, d: the rows of the vocabulary and the model width
inline int inkling_drafter_proof(backend::Backend& bk, size_t vocab, size_t d) {
    const Drafts alone = drafts_of(bk, 1, vocab, d, 24, false), shared = drafts_of(bk, 1, vocab, d, 24, true);
    int bad = alone.empty() || alone.size() != shared.size();
    for (size_t i = 0; i < std::min(alone.size(), shared.size()); i++) bad += alone[i] != shared[i];
    std::printf("  drafts after a turn change: %zu drafts, %d differ from the chat alone\n", alone.size(), bad);
    return bad;
}

}  // namespace tona::testing
