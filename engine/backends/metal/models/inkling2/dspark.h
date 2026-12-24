// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling-2-Mini DSpark 3-layer speculative drafter and BF16 Markov RNN head on Metal.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/metal/device.h"
#include "backends/metal/matmul.h"
#include "backends/metal/models/inkling2/kv_step.h"
#include "backends/metal/weights.h"
#include "gguf/gguf.h"

namespace tona::metal::ink {

struct DsparkCfg {
    int64_t max_ctx = 0;
    int64_t target_d = 0;
    int64_t vocab_real = 0;
    int64_t vocab_pad = 0;
    int chunk = 0;
    int64_t n_visits = 0;
};

struct DsparkDraftReq {
    int32_t last_tok = 0;
    const float* anchor_emb = nullptr;
    int64_t pos = 0;
    int nb = 0;
    Mat lm_head;
};

class DSpark {
public:
    static constexpr int kLayers = 3;
    static constexpr int kTargets = 4;
    static constexpr int kMaxBlock = 8;

    DSpark(Device& dev, const Gguf& g, const DsparkCfg& cfg);

    void inject(const Buf& feats, int n, int feat_stride, int64_t pos0);
    void draft(const DsparkDraftReq& req, std::vector<int32_t>& out_tokens, std::vector<float>& out_probs);
    void reset_state();
    size_t state_bytes() const;
    size_t kv_row_bytes() const;
    void export_state(uint8_t* host) const;
    void import_state(const uint8_t* host);
    void export_kv(uint8_t* host, int64_t n_pos) const;
    // Shared-memory buffer and bytes of one position of each K and V cache export_kv writes, in its order
    void kv_planes(std::vector<std::pair<const uint8_t*, size_t>>& out) const;
    void import_kv(const uint8_t* host, int64_t n_pos);
    // Positions of the full-attention layer's K and V caches, which grow in steps like the global visits' rows
    int64_t kv_cap() const { return kv_cap_; }
    // K to cap positions, then V, keeping the first `live`: the extra peak is one cache. A failed allocation throws
    void grow_kv(int64_t cap, int64_t live);
    void shrink_kv(int64_t cap);  // back to cap positions, zeroed

    const std::vector<int64_t>& target_layers() const { return target_layers_; }
    uint64_t vram_bytes() const { return w_.mapped_bytes(); }

private:
    struct Layer {
        Mat q, k, v, o, k_ctx, v_ctx, gate, up, down;
        Buf attn_norm, q_norm, k_norm, k_ctx_norm, ffn_norm, ctx_mix, ctx_norm;
        bool is_swa = false;
        uint32_t ring = 0;
        Buf K_cache, V_cache;
    };

    void load_weights(const Gguf& g);
    void alloc_scratch(size_t vocab_alloc);
    void write_rope(int64_t pos0, int n);
    void run_layer(Dispatch& d, int l, int nb, int64_t pos);

    Device& dev_;
    Weights w_;
    MvConfig mvc_;
    int64_t d_ = 0, ff_ = 0, nh_ = 0, nkv_ = 0, hd_ = 0, swa_ = 0, rank_ = 0, vocab_ = 0, max_ctx_ = 0;
    int cap_ = 0;
    int64_t kv_cap_ = 0;
    float eps_ = 1e-6f, rope_base_ = 1e6f, softcap_ = 30.0f;
    std::vector<int64_t> target_layers_;
    Layer layers_[kLayers];

    Buf tok_norm_, out_norm_, mask_embd_, markov_ctx_mix_, markov_ctx_norm_, joint_bias_, w2_bias_;
    Mat joint_proj_, markov_w1_, markov_w2_;
    uint32_t w1_bf16_ = 1;

    // Scratch buffers
    Buf ctx_tmp_, kv_tmp_, f_rnn_, anchor_, x_, xn_, q_, k_, v_, o_, g_, u_, h_out_, base_lg_, m_lg_;
    Buf state_, joint_in_, joint_out_, markov_, blk_max_, blk_sum_, blk_idx_, prev_tok_, out_tok_, out_prob_, cs_;
    Buf attn_part_;
};

}  // namespace tona::metal::ink
