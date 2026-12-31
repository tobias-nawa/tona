// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GPU DSpark 3-layer drafter for Inkling-2-Mini (Q8_0 backbone + BF16 Markov RNN head + FP16 draft KV cache).
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

#include "backends/hip/kernels/matvec/matvec.h"
#include "backends/hip/platform/guarded_copy.h"
#include "backends/hip/runtime/inkling/device_arena.h"
#include "backends/hip/runtime/inkling/weights.h"
#include "gguf/gguf.h"

namespace tona::gpu::inkling {

struct DsparkCtxMixArgs {
    const float *feats, *mix, *norm;  // feats: [4][feat_stride][d]
    float* out;                       // [n][d]
    int n, feat_stride, d;
    float eps;
};

struct DsparkRopeKvArgs {
    float* x;         // [n][nh * hd]
    const float* nw;  // [hd]
    _Float16* cache;  // optional KV cache [cells][nh * hd]
    int n, nh, hd;
    int64_t pos0, ring;
    float eps, rope_base;
    const int64_t* pos_dev = nullptr;
};

struct DsparkAttnArgs {
    const float *q, *k_blk, *v_blk;
    const _Float16 *K_ctx, *V_ctx;
    float* out;
    int nh, nkv, hd, nb;
    int64_t pos, window, ring;
    const int64_t* pos_dev = nullptr;
    float* scratch = nullptr;
};
constexpr int kDsparkSplits = 8;

struct DsparkMarkovInArgs {
    const float *state, *h_out, *f_rnn;
    const uint16_t* w1;  // BF16 [vocab][rank]
    const int32_t* prev_tok;
    float* joint_in;  // [2*rank + 2*d]
    int rank, d;
};

struct DsparkGruArgs {
    const float *joint, *bias;  // [3*rank]
    float *state, *markov;      // [rank]
    int rank;
};

struct DsparkPickArgs {
    const float *base_lg, *m_lg, *bias;
    float *blk_max, *blk_sum;
    int32_t* blk_idx;
    int32_t* out_tok;
    float* out_prob;
    int vocab;
    float softcap;
};

struct DsparkKvWriteArgs {
    const float* src;
    _Float16* cache;
    int n, width;
    int64_t pos0, ring;
};

struct DsparkInputArgs {
    const float *anchor_emb, *tok_norm, *mask_embd;
    float* out;
    int nb, d;
    float eps;
};

struct DsparkDraftReq {
    int32_t last_tok;
    const float* anchor_emb_dev;
    int64_t pos;
    int nb;
    const DevMat* lm_head;
};

void dspark_ctx_mix(const DsparkCtxMixArgs& a, hipStream_t st);
void dspark_head_norm_rope(const DsparkRopeKvArgs& a, hipStream_t st);
void dspark_kv_write_f16(const DsparkKvWriteArgs& a, hipStream_t st);
void dspark_build_inputs(const DsparkInputArgs& a, hipStream_t st);
void dspark_attend(const DsparkAttnArgs& a, hipStream_t st);
void dspark_swiglu_inplace(float* gate, const float* up, int64_t n, hipStream_t st);
void dspark_add_inplace(float* x, const float* y, int64_t n, hipStream_t st);
void dspark_markov_in(const DsparkMarkovInArgs& a, hipStream_t st);
void dspark_gru_update(const DsparkGruArgs& a, hipStream_t st);
void dspark_pick_token(const DsparkPickArgs& a, hipStream_t st);

struct DsparkCfg {
    int64_t max_ctx = 0;
    int64_t target_d = 0;
    int64_t target_n_visits = 0;
    int64_t vocab_real = 0;
    int64_t vocab_pad = 0;
    int chunk = 1024;
};

class DSpark {
public:
    static constexpr int kLayers = 3;
    static constexpr int kTargets = 4;
    static constexpr int kMaxBlock = 8;

    DSpark(const Gguf& g, const DsparkCfg& cfg);
    ~DSpark();
    DSpark(const DSpark&) = delete;
    DSpark& operator=(const DSpark&) = delete;

    // Inject n accepted tokens' target features [4][feat_stride][d] at positions pos0..pos0+n-1
    void inject(const float* feats_dev, int n, int feat_stride, int64_t pos0, hipStream_t st);

    // Draft (nb - 1) tokens after last_tok (anchor embedding on device [d]) at position pos
    void draft(const DsparkDraftReq& req, std::vector<int32_t>& out_tokens, std::vector<float>& out_probs,
               hipStream_t st);

    void reset_state(hipStream_t st = nullptr);
    // The first row of the global cache that belongs to the conversation that runs (Forward::set_region): position p
    // lives in row row0 + p. The rings are state, not rows. The draft graphs hold the cache pointers and are captured
    // again when the first row changes.
    void set_region(int64_t row0) { row0_ = row0; }
    // Rows [from, from + rows) of the global cache down to `to` (to < from)
    void move_rows(int64_t from, int64_t to, int64_t rows, hipStream_t st);
    size_t state_bytes() const;
    size_t kv_row_bytes() const;
    // Pieces of the drafter's state and of its first n_pos cache rows, host side in order, appended to `out`
    void state_regions(uint8_t*& host, std::vector<GuardedCopy::Region>& out) const;
    void kv_regions(uint8_t*& host, int64_t n_pos, std::vector<GuardedCopy::Region>& out) const;
    // Device buffer and bytes of one position of each K and V cache that export_kv writes, in its order
    void kv_planes(std::vector<std::pair<const uint8_t*, size_t>>& out) const;
    const std::vector<int64_t>& target_layers() const { return target_layers_; }
    size_t vram_bytes() const { return vram_; }
    const DeviceArena& arena() const { return arena_; }
    static size_t estimate_bytes(const Gguf& g, int64_t max_ctx);
    static size_t fixed_bytes(const Gguf& g);             // everything except the cache of the global layer
    static int64_t kv_bytes_per_position(const Gguf& g);  // that cache, per context position

private:
    struct Layer {
        DevMat q, k, v, o, k_ctx, v_ctx, gate, up, down;
        const float *attn_norm, *q_norm, *k_norm, *k_ctx_norm, *ffn_norm, *ctx_mix, *ctx_norm;
        bool is_swa = false;
        _Float16 *K_cache = nullptr, *V_cache = nullptr;
        int64_t ring = 0;
    };

    // The cache pointers a pass of the current conversation uses: the global layer from the first row of its region
    _Float16* k_cache(const Layer& L) const { return L.is_swa ? L.K_cache : L.K_cache + (size_t)(row0_ * nkv_ * hd_); }
    _Float16* v_cache(const Layer& L) const { return L.is_swa ? L.V_cache : L.V_cache + (size_t)(row0_ * nkv_ * hd_); }
    void* alloc_dev(size_t bytes);
    void release() noexcept;
    DevMat upload_mat(const TensorInfo* t);
    const float* upload_f32(const TensorInfo* t);
    void load_weights(const Gguf& g);
    void alloc_scratch(size_t vocab_alloc, int chunk);
    void mm_q(const DevMat& m, const float* x, float* y, int rows, hipStream_t st, bool pre_quant = false);
    void run_layer(int l, int nb, int64_t pos, const int64_t* pos_dev, hipStream_t st);
    void draft_body(const DsparkDraftReq& req, const int64_t* pos_dev, hipStream_t st);
    void capture_draft(const DsparkDraftReq& req);
    void replay_draft(const DsparkDraftReq& req, hipStream_t st);

    int64_t d_ = 0, ff_ = 0, nh_ = 0, nkv_ = 0, hd_ = 0, swa_ = 0, rank_ = 0, vocab_ = 0, max_ctx_ = 0;
    float eps_ = 1e-6f, rope_base_ = 1e6f, softcap_ = 30.0f;
    std::vector<int64_t> target_layers_;
    Layer layers_[kLayers];
    const float *tok_norm_ = nullptr, *out_norm_ = nullptr, *mask_embd_ = nullptr;
    const float *markov_ctx_mix_ = nullptr, *markov_ctx_norm_ = nullptr;
    const float *joint_bias_ = nullptr, *w2_bias_ = nullptr;
    DevMat joint_proj_, markov_w1_, markov_w2_;

    // Scratch buffers
    float *ctx_tmp_ = nullptr, *kv_tmp_ = nullptr, *f_rnn_ = nullptr, *x_ = nullptr, *xn_ = nullptr;
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *o_ = nullptr, *g_ = nullptr, *u_ = nullptr;
    float *h_out_ = nullptr, *base_lg_ = nullptr, *m_lg_ = nullptr;
    float *state_ = nullptr, *joint_in_ = nullptr, *joint_out_ = nullptr, *markov_ = nullptr;
    float *blk_max_ = nullptr, *blk_sum_ = nullptr, *attn_scratch_ = nullptr;
    int32_t *blk_idx_ = nullptr, *prev_dev_ = nullptr, *out_tok_dev_ = nullptr;
    int64_t* pos_dev_ = nullptr;
    float* out_prob_dev_ = nullptr;
    int32_t* out_tok_pin_ = nullptr;
    float* out_prob_pin_ = nullptr;
    _Float16* xh_ = nullptr;
    int8_t* xq_ = nullptr;
    tona::gpu::Q8Meta* xm_ = nullptr;
    hipStream_t cap_ = nullptr;
    hipGraphExec_t draft_exec_[kMaxBlock + 1] = {};
    const void* draft_lm_w_[kMaxBlock + 1] = {};
    const float* draft_anc_[kMaxBlock + 1] = {};
    bool draft_warm_[kMaxBlock + 1] = {};
    int64_t row0_ = 0, draft_row0_[kMaxBlock + 1] = {};
    bool graph_on_ = true;
    DeviceArena arena_;  // device buffers from large blocks (device_arena.h)
    size_t vram_ = 0;
};

}  // namespace tona::gpu::inkling
