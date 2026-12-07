// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// LiLiCorr scorer of the DFlash drafter for Bolt on CUDA: candidate lattice (2 transformer layers over 56 nodes) from
// the target head's logits of the mask slots. Everything runs on the device, one enqueue per draft, the walk on the
// host.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/lc_ops.h"
#include "gguf/gguf.h"
#include "models/binder.h"
#include "models/nemotron_h/ref/lilicorr.h"

namespace tona::cuda {

// Token embedding table of the target (device-visible), for the candidates' embeddings
struct LcEmbed {
    const uint8_t* ptr = nullptr;
    uint32_t type = 0;
    int64_t row_bytes = 0;
    int64_t vocab = 0;
};

class LilicorrCuda {
public:
    LilicorrCuda(const Gguf& draft, const LcEmbed& emb);

    const ref::LiLiCorrParams& params() const { return p_; }
    size_t bytes() const { return bytes_; }
    // Queues the scorer on st; inputs are device pointers: logits [slots][vocab], hidden [slots][n_embd] (post
    // output_norm), anchor [n_embd]. Scores and the NaN count are copied to pinned host memory in the same stream.
    // mark (optional): called between the stages for the drafter's timing (TONA_DRAFT_PROF=2)
    void enqueue(const float* logits, const float* hidden, const float* anchor, cudaStream_t st,
                 const std::function<void()>& mark = {});
    // After the stream is synchronised: lattice and greedy walk
    void fetch(ref::LiLiCorrLattice& out) const;

private:
    struct Layer {
        const float *attn_norm = nullptr, *ffn_norm = nullptr;
        kern::lc::Linear in_proj, out_proj, ffn_up, ffn_down;
    };
    float* alloc_f(size_t n);
    const float* upload_vec(const std::vector<float>& v);
    kern::lc::Linear upload_linear(Binder& b, const std::string& prefix, int64_t in_dim, int64_t out_dim);
    void bind_weights(const Gguf& g);
    void alloc_scratch();
    void linear(kern::lc::LinearArgs a, cudaStream_t st);
    void run_layer(const Layer& L, cudaStream_t st);
    void score(cudaStream_t st);

    LcEmbed emb_;
    ref::LiLiCorrParams p_;
    std::vector<DevBuf> bufs_;
    size_t bytes_ = 0;
    kern::lc::Linear token_proj_, pass_proj_, context_proj_, feat_up_, feat_down_;
    kern::lc::Linear factor_in_, out_head_, in_head_, anchor_head_;
    const float *feat_norm_w_ = nullptr, *feat_norm_b_ = nullptr, *slot_emb_ = nullptr, *rank_emb_ = nullptr;
    const float *attn_bias_ = nullptr, *out_norm_ = nullptr, *anchor_norm_ = nullptr;
    std::vector<Layer> layers_;
    int32_t* cands_ = nullptr;
    uint32_t* nan_ = nullptr;
    float *feats_ = nullptr, *tok_emb_ = nullptr, *x_ = nullptr, *pass_ = nullptr, *fh_ = nullptr, *fout_ = nullptr;
    float *anchor_h_ = nullptr, *norm_ = nullptr, *qkv_ = nullptr, *ctx_ = nullptr, *mlp_ = nullptr, *xhat_ = nullptr;
    float *ahat_ = nullptr, *fac_in_ = nullptr, *fac_ = nullptr, *out_v_ = nullptr, *in_v_ = nullptr, *anc_v_ = nullptr;
    float *scores_ = nullptr, *part_val_ = nullptr, *part_ = nullptr;
    int32_t* part_id_ = nullptr;
    double *part_mx_ = nullptr, *part_z_ = nullptr;
    PinnedBuf h_scores_, h_cands_, h_nan_;
    size_t n_scores_ = 0;
};

}  // namespace tona::cuda
