// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU reference of the LiLiCorr DFlash speculative decoding head (Nemotron 3.5 Bolt 74B-A9B): oracle for GPU backends
// and unit tests. Structure follows llama.cpp d9ee007 src/models/dflash.cpp and common/speculative.cpp.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "models/binder.h"
#include "models/model_base.h"

namespace tona::ref {

// Full LiLiCorr lattice output: top-K candidates per slot (descending by target-head logit) and scaled cosine scores.
// Slot 0 scores live in first_scores[j]; slot s > 0 scores from predecessor rank i to candidate rank j live at
// trans_scores[((s - 1) * top_k + i) * top_k + j].
struct LiLiCorrLattice {
    int64_t slots = 0;                // block_size - 1
    int64_t top_k = 0;                // lilicorr.candidate_topk
    std::vector<int32_t> candidates;  // [slots][top_k]
    std::vector<float> first_scores;  // [top_k]
    std::vector<float> trans_scores;  // [slots - 1][top_k][top_k]
    std::vector<int32_t> tokens;      // [slots]: greedy walk token IDs
    std::vector<float> probs;         // [slots]: softmax(scores)[chosen] per slot
};

struct LiLiCorrParams {
    int64_t n_embd = 0;        // dflash.embedding_length
    int64_t n_layer_base = 0;  // dflash.block_count: scorer blocks start at blk.<n_layer_base>
    int64_t block_size = 0;    // dflash.block_size
    int64_t hidden = 0;        // lilicorr.hidden_size
    int64_t top_k = 0;         // lilicorr.candidate_topk
    int64_t heads = 0;         // lilicorr.num_heads
    int64_t layers = 0;        // lilicorr.num_layers
    int64_t factor_dim = 0;    // lilicorr.factor_dim
    int64_t mlp_hidden = 0;    // lilicorr.mlp_hidden_size
    float rms_eps = 1e-6f;     // dflash.attention.layer_norm_rms_epsilon
    float vector_eps = 1e-4f;  // lilicorr.vector_eps
    float logit_scale = 8.0f;  // lilicorr.logit_scale

    int64_t slots() const { return block_size - 1; }
    int64_t nodes() const { return slots() * top_k; }
};

class LiLiCorr {
public:
    LiLiCorr(Binder& b, const ModelBase& target, const LiLiCorrParams& p);

    const LiLiCorrParams& params() const { return p_; }

    // Evaluates the full LiLiCorr lattice and greedy walk on one noise block:
    //   logits:      [slots][vocab] target LM head logits for mask positions 1..block_size-1
    //   pass_hidden: [slots][n_embd] post-output_norm backbone hidden states for mask positions 1..block_size-1
    //   anchor_ctx:  [n_embd] encoder context vector g_{pos-1}
    LiLiCorrLattice evaluate(const float* logits, const float* pass_hidden, const float* anchor_ctx) const;

    // Convenience wrapper matching DFlash::select: returns greedy-walked draft token IDs, optionally writing transition
    // probabilities and/or the full lattice for GPU cross-checking.
    std::vector<int32_t> select(const float* logits, const float* pass_hidden, const float* anchor_ctx,
                                std::vector<float>* probs = nullptr, LiLiCorrLattice* lattice = nullptr) const;

    // Pure greedy walk over an already-scored lattice (fills tokens and probs).
    static void greedy_walk(LiLiCorrLattice& lat);

private:
    struct Linear {
        T w = nullptr;
        float scale = 1.0f;
        bool has_scale = false;
        std::vector<float> bias;
    };

    struct ScorerLayer {
        std::vector<float> attn_norm, ffn_norm;
        Linear in_proj, out_proj, ffn_up, ffn_down;
    };

    static Linear bind_linear(Binder& b, const std::string& prefix, int64_t in_dim, int64_t out_dim);
    static void apply_linear(const Linear& L, const float* x, float* y, int64_t nb);

    void build_candidates(const float* logits, LiLiCorrLattice& lat, std::vector<float>& features) const;
    void build_node_states(const LiLiCorrLattice& lat, const std::vector<float>& features, const float* pass_hidden,
                           std::vector<float>& x) const;
    void run_attention(const ScorerLayer& L, const std::vector<float>& norm_x, std::vector<float>& out) const;
    void run_layer(const ScorerLayer& L, std::vector<float>& x) const;
    void score_lattice(const std::vector<float>& x, const std::vector<float>& anchor, LiLiCorrLattice& lat) const;

    const ModelBase& target_;
    LiLiCorrParams p_;
    Linear token_proj_, pass_hidden_proj_, context_proj_;
    std::vector<float> feat_norm_w_, feat_norm_b_;
    Linear feat_up_, feat_down_;
    std::vector<float> slot_emb_, rank_emb_, attn_bias_;
    std::vector<ScorerLayer> layers_;
    std::vector<float> out_norm_, anchor_norm_;
    Linear factor_in_, out_head_, in_head_, anchor_out_head_;
};

}  // namespace tona::ref
