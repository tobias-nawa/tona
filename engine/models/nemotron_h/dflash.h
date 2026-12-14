// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU reference of the DFlash drafter (DFlash2 for Qwen3.8-Flash-Next and LiLiCorr for Nemotron 3.5 Bolt): oracle for
// GPU backends and for measuring acceptance rate. Structure follows llama.cpp d9ee007 src/models/dflash.cpp and
// common/speculative.cpp.
//
// Context: for each accepted token the inputs of the target layers -> fc -> RMSNorm; from that, K and V of every
// drafter layer in its own cache (inject), plus g_p in a small per-context ring for LiLiCorr. Draft: one block
// [last token, mask x (n - 1)] at pos ... pos + n - 1 through the drafter layers with non-causal attention over cache
// and block (with optional attention sinks), the target model's head, then either the DFlash2 selector or the LiLiCorr
// lattice head.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "gguf/gguf.h"
#include "models/model_base.h"
#include "models/nemotron_h/ref/lilicorr.h"

namespace tona::ref {

class DFlash {
public:
    DFlash(const Gguf& draft, const ModelBase& target);

    const std::vector<int64_t>& target_layers() const { return target_layers_; }
    int block_size() const { return block_size_; }
    bool has_lilicorr() const { return lilicorr_ != nullptr; }
    bool has_dspark() const { return is_dspark_; }
    const LiLiCorr* lilicorr() const { return lilicorr_.get(); }

    // feat: inputs of the target layers target_layers() for the token at position pos, [n_layers * d]
    void inject(const float* feat, int64_t pos);
    // Encoder context vector g_pos stored by inject() in the per-context ring (size block_size + 1); throws if absent
    const float* anchor_context(int64_t pos) const;
    // n - 1 draft tokens after last (position pos); the context must be fed up to pos - 1
    std::vector<int32_t> draft(int32_t last, int64_t pos, int n);
    void reset();

    // Building blocks, also for the drafter on the GPU: embedding (target model), DFlash2 selector over the logits
    // [n - 1][vocab] and gates [n - 1][rank], and LiLiCorr head over logits, pass_hidden [slots][d] and anchor [d]
    int32_t mask_token() const { return mask_token_; }
    void embed(int32_t token, float* out) const;
    // Optional picker for sampled speculative drafting: receives top-k candidate token IDs and their bigram-adjusted
    // logits for one slot, returning the chosen candidate index in [0, top_k). When empty, walks greedily (argmax).
    using PickFn = std::function<int(const std::vector<int32_t>& cand, const std::vector<float>& scores)>;
    // probs (optional): softmax of the scores at the chosen candidate per position, estimate of acceptance
    std::vector<int32_t> select(int32_t last, const float* logits, const float* gate, int n,
                                std::vector<float>* probs = nullptr, const PickFn& pick = {}) const;
    std::vector<int32_t> select_lilicorr(const float* logits, const float* pass_hidden, const float* anchor_ctx,
                                         std::vector<float>* probs = nullptr, LiLiCorrLattice* lattice = nullptr) const;

private:
    struct Layer {
        const TensorInfo *attn_norm = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
        const TensorInfo *q_norm = nullptr, *k_norm = nullptr, *ffn_norm = nullptr;
        const TensorInfo *gate = nullptr, *up = nullptr, *down = nullptr;
        const TensorInfo *attn_conv_base = nullptr, *attn_conv_proj = nullptr;
        const TensorInfo *ffn_conv_base = nullptr, *ffn_conv_proj = nullptr;
        float q_scale = 1.0f, k_scale = 1.0f, v_scale = 1.0f, o_scale = 1.0f;
        float gate_scale = 1.0f, up_scale = 1.0f, down_scale = 1.0f;
        bool has_q_scale = false, has_k_scale = false, has_v_scale = false, has_o_scale = false;
        bool has_gate_scale = false, has_up_scale = false, has_down_scale = false;
        std::vector<float> attn_norm_w, q_norm_w, k_norm_w, ffn_norm_w, attn_base, ffn_base, attn_sinks;
        std::vector<std::vector<float>> K, V;  // by position, [n_kv * hd]
    };

    uint64_t read_hparams(const Gguf& g);
    void check_target_shapes(uint64_t raw_mask);
    bool validate_head_kind(const Gguf& g) const;
    void bind_layers(Binder& b, int64_t n_layer);
    void bind_head(Binder& b, const Gguf& g, int64_t n_layer, bool has_lc);
    void kv_rope_norm(Layer& L, float* k, int64_t pos) const;
    struct AttnIn {
        const Layer& L;
        const std::vector<float>&q, &k, &v;
        int64_t pos;
        int n;
    };
    void gather_scores(const AttnIn& in, int t, int64_t hh, std::vector<double>& s,
                       std::vector<const float*>& vs) const;
    std::vector<float> attend(const Layer& L, const std::vector<float>& q, const std::vector<float>& k,
                              const std::vector<float>& v, int64_t pos, int n) const;
    void layer_attention(Layer& L, std::vector<float>& x, int64_t pos, int n) const;
    void layer_ffn(const Layer& L, std::vector<float>& x, int n) const;
    // Convolution over the block with kernel 2 (side 0: input, 1: output), weight = dynamic + base
    void conv(std::vector<float>& x, const std::vector<float>& dyn, const std::vector<float>& base, int side,
              int n) const;

    const ModelBase& target_;
    int64_t d_ = 0, n_head_ = 0, n_kv_ = 0, hd_ = 0, ff_ = 0, n_swa_ = 0, block_kernel_ = 0, group_ = 0;
    int64_t rank_ = 0, top_k_ = 0;
    int block_size_ = 16;
    int32_t mask_token_ = 0;
    float eps_ = 0, rope_base_ = 0;
    float fc_scale_ = 1.0f;
    bool has_fc_scale_ = false, is_dspark_ = false;
    std::vector<int64_t> target_layers_;
    std::vector<Layer> layers_;
    const TensorInfo *fc_ = nullptr, *sel_hidden_ = nullptr, *sel_prev_ = nullptr, *sel_next_ = nullptr;
    std::vector<float> enc_norm_, out_norm_;
    std::unique_ptr<LiLiCorr> lilicorr_;
    std::vector<float> g_ring_;   // [block_size_ + 1][d_]: encoder context vectors for LiLiCorr
    std::vector<int64_t> g_pos_;  // position stored in each ring slot (-1: empty)
};

}  // namespace tona::ref
