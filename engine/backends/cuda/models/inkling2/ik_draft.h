// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling-2-Mini DSpark speculative drafter on CUDA (3-layer non-causal GQA backbone with per-layer target feature
// mixing + RNN Markov head). Shares the target model's token embedding (host lookup) and LM head (Q5_K in VRAM).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/kv/kv_plane_widths.h"
#include "gguf/gguf.h"
#include "models/inkling/inkling2_loop.h"

namespace tona::cuda {

struct IkDraftReq {
    int32_t anchor_tok = 0;
    int64_t pos = 0;
    int n_draft = 3;
    const DevBuf* lm_head = nullptr;
    uint32_t lm_type = 0;
};

class IkDrafter {
public:
    static constexpr int kDraftHd = 128;  // equals kIkDraftHd (ik_draft_ops.h)
    IkDrafter(const Gguf& draft, const Inkling2LoopModel& target, int64_t max_ctx);

    const std::vector<int64_t>& target_layers() const { return taps_; }
    int block_size() const { return block_size_; }
    size_t vram_bytes() const { return vram_bytes_; }
    size_t kv_bytes_held() const;   // the caches that grow with the context (the full-attention layer)
    void resize_ctx(int64_t rows);  // gives them `rows` positions; the contents are cleared

    void reset(cudaStream_t st = nullptr);
    // The first row of the global cache that belongs to the conversation that runs (IkForward::set_region): position p
    // lives in row row0 + p. The rings are state, not rows.
    void set_region(int64_t row0) { row0_ = row0; }
    void move_rows(int64_t from, int64_t to, int64_t rows, cudaStream_t st);
    // The live state (f_rnn and the rings) to and from host memory, state_bytes() long
    void export_live(uint8_t* host, cudaStream_t st) const;
    void import_live(const uint8_t* host, cudaStream_t st);
    size_t state_bytes() const;
    size_t kv_row_bytes() const;
    void save(cudaStream_t st);
    void restore(cudaStream_t st);
    void export_saved(uint8_t* host, cudaStream_t st) const;
    void import_saved(const uint8_t* host, cudaStream_t st);
    std::vector<KvPlane> kv_planes() const;  // K then V of every layer that holds the whole context
    // Inject n_tok committed tokens' target features [n_tok][4][d] starting at pos_start into the draft KV caches
    // and update f_rnn (for the last token of the call, pos_start + n_tok - 1).
    void inject(const float* feats_dev, int n_tok, int64_t pos_start, cudaStream_t st);
    // Draft req.n_draft tokens (1 <= n_draft < block_size) after req.anchor_tok at req.pos.
    void draft(const IkDraftReq& req, std::vector<int32_t>& out_tokens, std::vector<float>& out_probs, cudaStream_t st);

private:
    struct Mat {
        DevBuf buf;
        uint32_t type = 0;
        int k = 0, out_rows = 0;
        int64_t row_bytes = 0;
    };
    struct Layer {
        Mat q, k, v, o, k_ctx, v_ctx, gate, up, down;
        DevBuf attn_norm, q_norm, k_norm, k_ctx_norm, ffn_norm, ctx_mix, ctx_norm;
        DevBuf kc, vc;  // F16 draft KV cache
        int swa = 0, ring = 0;
    };

    // The cache of a layer for the conversation that runs: a global layer from the first row of its region
    __half* kc_of(const Layer& L) const {
        return L.kc.as<__half>() + (L.ring > 0 ? 0 : (size_t)(row0_ * nkv_ * kDraftHd));
    }
    __half* vc_of(const Layer& L) const {
        return L.vc.as<__half>() + (L.ring > 0 ? 0 : (size_t)(row0_ * nkv_ * kDraftHd));
    }
    Mat upload_mat(const TensorInfo& t);
    DevBuf upload_f32(const TensorInfo& t);
    DevBuf upload_raw(const TensorInfo& t);
    void load_shared_weights(const Gguf& g);
    void load_layers(const Gguf& g, int n_layer);
    void alloc_scratch();
    void run_markov_head(int32_t anchor_tok, int nd, cudaStream_t st);
    void mv(const Mat& m, const float* x, float* y, int nb, cudaStream_t st);
    void mv_preq(const Mat& m, const float* x, float* y, int nb, cudaStream_t st);

    const Inkling2LoopModel& target_;
    int d_ = 0, ff_ = 0, nh_ = 0, nkv_ = 0, block_size_ = 8, markov_rank_ = 256, vocab_real_ = 0;
    int64_t max_ctx_ = 0, row0_ = 0;
    float eps_ = 1e-6f, rope_base_ = 1e6f, softcap_ = 30.0f;
    std::vector<int64_t> taps_;
    std::vector<Layer> layers_;
    size_t vram_bytes_ = 0;

    // Shared / Markov weights
    DevBuf tok_norm_, out_norm_, mask_embd_;
    DevBuf markov_ctx_mix_, markov_ctx_norm_, markov_w1_, markov_w2_, markov_w2_b_, joint_proj_, joint_proj_b_;

    // Persistent scratch & pinned host buffers
    DevBuf f_rnn_, ctx_tmp_, x_, xn_, q_, k_, v_, attn_o_, part_o_, part_m_, part_s_, g_, u_, act_, xq_, xm_;
    DevBuf hidden_, base_logits_, rnn_state_, joint_in_, joint_out_, markov_vec_;
    DevBuf markov_parts_, prev_tok_dev_, out_tok_dev_, out_prob_dev_;
    DevBuf saved_;
    PinnedBuf host_anchor_, host_out_tok_, host_out_prob_;
};

class IkForward;
// The planes of the saved KV rows: those of the global visits, then those of the drafter (when there is one)
std::vector<KvPlane> ik_kv_planes(const IkForward& fw, const IkDrafter* dr);

// The saved states of the target and of the drafter, one after the other (stash() and unstash())
void ik_export_saved(const IkForward& fw, const IkDrafter* dr, uint8_t* host, cudaStream_t st);
void ik_import_saved(IkForward& fw, IkDrafter* dr, const uint8_t* host, cudaStream_t st);

}  // namespace tona::cuda
