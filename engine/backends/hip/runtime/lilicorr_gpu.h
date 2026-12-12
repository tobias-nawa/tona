// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Standalone GPU scorer for LiLiCorr DFlash (Nemotron 3.5 Bolt 74B-A9B): runs outside k_mega (zero VGPR impact on
// the target megakernel), eliminates the 3.6 MB logits D2H copy, and keeps token_embd in host RAM (56 candidate rows
// dequantized on CPU, saving ~570 MB VRAM). Host-includable header; kernels live in gpu/lilicorr_gpu_kernels.hip.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "models/binder.h"
#include "models/model_base.h"
#include "models/nemotron_h/ref/lilicorr.h"

namespace tona::gpu {

namespace lc {

// One uploaded linear projection (F16 type 1 or NVFP4 type 40) with F32 bias and optional per-tensor NVFP4 scale
struct Linear {
    const void* w = nullptr;
    const float* bias = nullptr;
    int64_t in = 0, out = 0;
    uint32_t type = 0;
    float scale = 1.0f;
};

constexpr int kTopkSplits = 32;

struct FeatPackArgs {
    const float* taps;
    float* feat;
    int nb, n_taps, d, bmax;
};

struct TopkArgs {
    const float *logits, *norm_w, *norm_b;
    int32_t* cands;
    float* feats;
    uint32_t* nan_cnt;
    float* part_val;
    int32_t* part_id;
    double *part_mx, *part_z;
    int64_t vocab;
    int slots, top_k;
};

struct LinearArgs {
    Linear L;
    const float* x;
    float* y;
    int nb;
    bool silu = false;
    bool add_res = false;
};

struct CombineArgs {
    float* x;
    const float *pass_states, *feat_out, *slot_emb, *rank_emb;
    int slots, top_k, hidden;
};

struct RmsNormArgs {
    const float *x, *w;
    float* y;
    int rows, cols;
    float eps;
};

struct AttnArgs {
    const float *qkv, *bias;
    float* ctx;
    int nodes, hidden, heads;
};

struct FactorInArgs {
    const float *x_hat, *a_hat;
    float* out;
    int nodes, hidden;
};

struct L2NormArgs {
    float* x;
    int rows, cols;
    float eps;
};

struct CosineArgs {
    const float *anchor_v, *out_v, *in_v;
    float *first_scores, *trans_scores;
    int slots, top_k, factor_dim;
    float logit_scale;
};

void launch_feat_pack(const FeatPackArgs& a, hipStream_t st);
void launch_topk_feat(const TopkArgs& a, hipStream_t st);
void launch_linear(const LinearArgs& a, hipStream_t st);
void launch_combine(const CombineArgs& a, hipStream_t st);
void launch_rmsnorm(const RmsNormArgs& a, hipStream_t st);
void launch_attn(const AttnArgs& a, hipStream_t st);
void launch_factor_in(const FactorInArgs& a, hipStream_t st);
void launch_l2norm(const L2NormArgs& a, hipStream_t st);
void launch_cosine(const CosineArgs& a, hipStream_t st);
void record_draft_prof(double backbone_ms, double scorer_ms);

}  // namespace lc

class LiLiCorrGpu {
public:
    LiLiCorrGpu(const Gguf& draft, const ModelBase& target, size_t& vram_bytes);
    ~LiLiCorrGpu();
    LiLiCorrGpu(const LiLiCorrGpu&) = delete;
    LiLiCorrGpu& operator=(const LiLiCorrGpu&) = delete;

    const ref::LiLiCorrParams& params() const { return p_; }

    // Runs the LiLiCorr scorer on device inputs:
    //   d_logits:      [slots][vocab] device f32 (target LM head output for mask slots 1..block_size-1)
    //   d_pass_hidden: [slots][n_embd] device f32 (post-output_norm backbone states for mask slots 1..block_size-1)
    //   d_anchor_ctx:  [n_embd] device f32 (encoder context vector g_{pos-1} from the anchor ring)
    // Writes the full scored lattice and greedy-walked tokens/probs into `out` on host.
    void run(const float* d_logits, const float* d_pass_hidden, const float* d_anchor_ctx, int64_t vocab,
             ref::LiLiCorrLattice& out, hipStream_t st = nullptr);

private:
    struct Layer {
        const float *attn_norm = nullptr, *ffn_norm = nullptr;
        lc::Linear in_proj, out_proj, ffn_up, ffn_down;
    };

    void* dev_alloc(size_t bytes, size_t& vram_bytes);
    void release() noexcept;
    float* upload_f32_vec(const std::vector<float>& v, size_t& vram_bytes);
    lc::Linear upload_linear(Binder& b, const std::string& prefix, int64_t in_dim, int64_t out_dim, size_t& vram_bytes);
    void alloc_scratch(size_t& vram_bytes);
    void lookup_token_embeddings(int64_t n) const;
    void run_layer(const Layer& L, hipStream_t st);
    void emit_post_emb(hipStream_t st);
    void fetch_scores(ref::LiLiCorrLattice& out, hipStream_t st);

    const ModelBase& target_;
    ref::LiLiCorrParams p_;
    std::vector<void*> dev_allocs_;
    std::vector<void*> host_allocs_;

    // Weights in VRAM
    lc::Linear token_proj_, pass_hidden_proj_, context_proj_;
    const float *feat_norm_w_ = nullptr, *feat_norm_b_ = nullptr;
    lc::Linear feat_up_, feat_down_;
    const float *slot_emb_ = nullptr, *rank_emb_ = nullptr, *attn_bias_ = nullptr;
    std::vector<Layer> layers_;
    const float *out_norm_ = nullptr, *anchor_norm_ = nullptr;
    lc::Linear factor_in_, out_head_, in_head_, anchor_out_head_;

    // Device scratch
    int32_t *d_cands_ = nullptr, *d_part_id_ = nullptr;
    uint32_t* d_nan_ = nullptr;
    double *d_part_mx_ = nullptr, *d_part_z_ = nullptr;
    float *d_part_val_ = nullptr, *d_feats_ = nullptr, *d_tok_emb_ = nullptr, *d_x_ = nullptr, *d_pass_ = nullptr;
    float *d_fh_ = nullptr, *d_fout_ = nullptr, *d_anchor_ = nullptr, *d_norm_ = nullptr;
    float *d_qkv_ = nullptr, *d_ctx_ = nullptr, *d_mlp_ = nullptr;
    float *d_xhat_ = nullptr, *d_ahat_ = nullptr, *d_fac_in_ = nullptr, *d_fac_ = nullptr;
    float *d_out_v_ = nullptr, *d_in_v_ = nullptr, *d_anc_v_ = nullptr;
    float *d_first_ = nullptr, *d_trans_ = nullptr;

    // Pinned host transfer buffers (tiny: cands 224 B, nan 4 B, scores 1.6 KB, tok_emb 917 KB)
    int32_t* h_cands_ = nullptr;
    uint32_t* h_nan_ = nullptr;
    float *h_tok_emb_ = nullptr, *h_scores_ = nullptr;
    hipEvent_t ev_cands_ = nullptr;
};

}  // namespace tona::gpu
