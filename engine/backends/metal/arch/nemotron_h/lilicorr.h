// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GPU LiLiCorr speculative scorer on Metal (arch/nemotron_h): mirrors engine/cpu/lilicorr.cpp on the GPU using
// gemm/mv + lilicorr.metal kernels, then runs LiLiCorr::greedy_walk on the tiny 7x8 lattice on CPU.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "backends/metal/device.h"
#include "backends/metal/matmul.h"
#include "backends/metal/weights.h"
#include "gguf/gguf.h"
#include "models/binder.h"
#include "models/nemotron_h/nemotron_h_moe.h"
#include "models/nemotron_h/ref/lilicorr.h"

namespace tona::metal::nh {

struct LiLiCorrInit {
    int64_t n_layer_base = 0;
    int block_size = 0;
    float rms_eps = 1e-6f;
};

struct LiLiCorrIn {
    Buf logits;   // [S][vocab] f32
    Buf hidden;   // [S][n_embd] f32
    Buf anchor;   // [n_embd] f32
    Mat tok_emb;  // target model token_embd matrix
};

class LiLiCorrPass {
public:
    LiLiCorrPass(Device& dev, Weights& w, Binder& b, const Gguf& g, const NemotronHMoeModel& m,
                 const LiLiCorrInit& init);

    void encode(id<MTLComputeCommandEncoder> enc, const LiLiCorrIn& in);
    // Reads the scored lattice from shared buffers and runs greedy_walk; fills tokens and probs
    void finish();

    const int32_t* tokens() const { return lat_.tokens.data(); }
    const float* probs() const { return lat_.probs.data(); }
    const ref::LiLiCorrLattice& lattice() const { return lat_; }
    const ref::LiLiCorrParams& params() const { return p_; }

private:
    struct Linear {
        T w = nullptr;
        T scale = nullptr;
        T bias = nullptr;
    };

    struct ScorerLayer {
        T attn_norm = nullptr, ffn_norm = nullptr;
        Linear in_proj, out_proj, ffn_up, ffn_down;
    };

    Linear bind_linear(Binder& b, const std::string& prefix, int64_t in_dim, int64_t out_dim);
    void alloc_scratch();
    void linear(Dispatch& d, const Linear& L, const Buf& x, const Buf& y, int nb);
    void rms(Dispatch& d, const Buf& x, const Buf& y, T w, int nb);
    void scorer_layer(Dispatch& d, const ScorerLayer& L);
    void score_lattice(Dispatch& d);

    Device& dev_;
    Weights& w_;
    uint32_t vocab_ = 0, topk_groups_ = 1, topk_per_ = 1;
    ref::LiLiCorrParams p_;
    MvConfig mvc_;

    Linear token_proj_, pass_hidden_proj_, context_proj_;
    T feat_norm_w_ = nullptr, feat_norm_b_ = nullptr, feat_up_w_ = nullptr, feat_up_b_ = nullptr;
    Linear feat_down_;
    T slot_emb_ = nullptr, rank_emb_ = nullptr, attn_bias_ = nullptr;
    std::vector<ScorerLayer> layers_;
    T out_norm_ = nullptr, anchor_norm_ = nullptr;
    Linear factor_in_, out_head_, in_head_, anchor_out_head_;

    // Scratch & lattice buffers
    Buf part_id_, part_val_, part_ms_, cand_, feat_;
    Buf tok_emb_, x_, pass_h_, fh_, feat_out_, anchor_;
    Buf h_norm_, qkv_, ctx_, tmp_, mid_;
    Buf fcat_, factors_, out_v_, in_v_, anc_v_;
    Buf first_scores_, trans_scores_;
    ref::LiLiCorrLattice lat_;
};

}  // namespace tona::metal::nh
