// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the planners of the Ornith family (qwen35moe) take from the shipped Q4_K_M file: the hyperparameters of its
// header and the bytes of its tensors by use, as Qwen35MoeModel::plan() sums them from the tensor directory (the token
// embedding apart, the MTP layer apart, the routed experts apart, the rest dense). The setup plans the cache with the
// engine's own functions on these numbers; engine/backends/cuda/tests/test_setup_plan_matrix.cpp compares them with the
// hyperparameters and, when the file is at hand (TONA_TEST_ORNITH_GGUF), with the sums of the file.
#pragma once

#include "models/model_base.h"
#include "models/qwen35moe/qwen35moe.h"

namespace tona::install {

struct OrnithFiles {
    uint32_t n_layer, d, vocab, full_attn_interval;
    uint32_t n_head, n_head_kv, head_dim, rope_dims;
    uint32_t dn_k_heads, dn_v_heads, dn_head_dim, dn_conv;
    uint32_t n_expert, n_expert_used, expert_ff, shexp_ff;
    uint64_t dense, embedding, experts, expert_bytes, mtp;
};

// Ornith-1.5-35B-Q4_K_M.gguf
inline constexpr OrnithFiles kOrnithFiles{40,
                                          2048,
                                          248320,
                                          4,
                                          16,
                                          2,
                                          256,
                                          64,
                                          16,
                                          32,
                                          128,
                                          4,
                                          256,
                                          8,
                                          512,
                                          512,
                                          1366190592ull,
                                          286064640ull,
                                          19503513600ull,
                                          1904640ull,
                                          546703360ull};

inline Qwen35Hparams ornith_hparams() {
    const OrnithFiles& f = kOrnithFiles;
    Qwen35Hparams h;
    h.n_layer = f.n_layer, h.d = f.d, h.vocab = f.vocab, h.full_attn_interval = f.full_attn_interval;
    h.n_head = f.n_head, h.n_head_kv = f.n_head_kv, h.head_dim = f.head_dim, h.rope_dims = f.rope_dims;
    h.dn_k_heads = f.dn_k_heads, h.dn_v_heads = f.dn_v_heads, h.dn_head_dim = f.dn_head_dim, h.dn_conv = f.dn_conv;
    h.n_expert = f.n_expert, h.n_expert_used = f.n_expert_used, h.expert_ff = f.expert_ff, h.shexp_ff = f.shexp_ff;
    h.n_mtp = f.mtp > 0 ? 1 : 0;  // nextn_predict_layers of the file
    return h;
}

inline WeightPlan ornith_weights() {
    const OrnithFiles& f = kOrnithFiles;
    WeightPlan w;
    w.dense = f.dense, w.embedding = f.embedding, w.experts = f.experts, w.expert_bytes = f.expert_bytes, w.mtp = f.mtp;
    w.experts_per_token = f.expert_bytes * f.n_expert_used * f.n_layer;
    return w;
}

}  // namespace tona::install
