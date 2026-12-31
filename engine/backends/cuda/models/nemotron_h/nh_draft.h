// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// DFlash / LiLiCorr drafter of Bolt on CUDA. Context: the target's feature taps (inputs of layers dflash.target_layers)
// -> fc -> RMSNorm give K, V of 5 drafter layers in sliding-window rings (and the anchor ring for LiLiCorr). Draft: one
// block [last, mask x 7] through the 5 layers (non-causal attention over ring and block), the target's LM head on the
// mask rows, then the LiLiCorr lattice (lilicorr.h) and its greedy walk. One stream with the target runner.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/draft_ops.h"
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/models/nemotron_h/lilicorr.h"
#include "backends/cuda/models/nemotron_h/nh_draft_plan.h"
#include "backends/cuda/models/nemotron_h/nh_weights.h"
#include "gguf/gguf.h"

namespace tona::cuda {

class NhDrafter {
public:
    static constexpr int kWindow =
        static_cast<int>(kNhDrafterWindow);  // positions injected after a prefill: the attention window of the drafter
    static constexpr int kMaxRows = 8;

    NhDrafter(const Gguf& draft, const NhWeights& w, const LcEmbed& emb, cudaStream_t st);

    // VRAM the drafter takes (weights, scratch, window), for the planner before it exists
    static size_t estimate_bytes(const Gguf& draft);

    const std::vector<int64_t>& tap_layers() const { return taps_; }
    int d() const { return d_; }
    float* feat_pass() const { return feat_.as<float>(); }   // [kMaxRows][ntaps * d]: taps of the last pass
    float* feat_window() const { return win_.as<float>(); }  // [kWindow][ntaps * d]: taps of a prefill's tail
    size_t bytes() const { return bytes_; }
    int block_size() const { return block_; }

    // m committed tokens of the last pass (positions pos - m ... pos - 1) enter the context; with emb ([nb][d], nb ==
    // block size) a block is drafted at pos
    void draft(int m, const float* emb, int nb, int64_t pos);
    // Rows of feat_window() are the positions base ... base + rows - 1
    void inject_window(int64_t base, int rows);

    bool result(std::vector<int32_t>& tokens, std::vector<float>& probs) const;
    // Host copies of the last block (TONA_LILICORR_CHECK / TONA_LILICORR_CPU): logits [nb-1][vocab], hidden, anchor
    const float* host_logits() const { return h_logits_.as<float>(); }
    const float* host_hidden() const { return h_hidden_.as<float>(); }
    const float* host_anchor() const { return h_anchor_.as<float>(); }
    bool host_mode() const { return host_mode_; }
    bool cpu_scorer() const { return cpu_scorer_; }

    // Rings (K, V of the layers and the anchor ring) to and from pinned host memory
    size_t ring_bytes() const { return ring_bytes_; }
    void save_ring(uint8_t* host);
    void load_ring(const uint8_t* host);

private:
    struct Layer {
        DevMat q, k, v, o, attn_cp, ffn_cp, gate, up, down;
        DevBuf attn_norm, ffn_norm, q_norm, k_norm, sinks, attn_base, ffn_base, Kc, Vc;
        float q_s = 1, k_s = 1, v_s = 1, o_s = 1, g_s = 1, u_s = 1, d_s = 1;
    };
    DevMat upload_mat(const TensorInfo& t, uint64_t want_k, uint64_t want_out_rows);
    DevBuf upload_f32(const TensorInfo& t, std::initializer_list<uint64_t> want_dims);
    void load_layers(const Gguf& g, size_t n_layer);
    uint8_t* arena_take(size_t bytes);
    void alloc_arena(const Gguf& g, size_t n_layer);
    void alloc_buffers();
    void quant(const float* x, int k, int nb);
    void mv(const DevMat& m, const float* x, float* y, int nb, bool quantize = true);
    void set_step(int64_t pos);
    void encode_inject(int m);
    void encode_block();
    void encode_attention(const Layer& L);
    void encode_ffn(const Layer& L);
    void encode_head();
    void fetch_host();
    void draft_impl(int m, const float* emb, int nb, int64_t pos);
    void mark(int i);
    void mark_next();
    void report_stages();

    cudaStream_t st_;
    const NhWeights& w_;
    int d_ = 0, nh_ = 0, nkv_ = 0, ff_ = 0, group_ = 0, swa_ = 0, block_ = 0, ring_ = 0, ring_rows_ = 0, p4_ = 0;
    float eps_ = 0, rope_base_ = 0, fc_scale_ = 1;
    int64_t vocab_ = 0;
    bool lilicorr_ = false, host_mode_ = false, cpu_scorer_ = false;
    std::vector<int64_t> taps_;
    DevMat fc_;
    DevBuf enc_norm_, out_norm_;
    std::vector<Layer> layers_;
    std::unique_ptr<LilicorrCuda> lc_;
    PinnedBuf stage_;
    DevBuf feat_, win_, step_, xq_, meta_, anchor_ring_, anchor_;
    DevBuf x_, hn_, h2_, qb_, kb_, vb_, ob_, ab_, dyn_, fg_, fu_, fa_, hid_, log_, dg_, dgn_;
    PinnedBuf h_logits_, h_hidden_, h_anchor_;
    std::vector<CudaGraphExec> g_inj_;
    CudaGraphExec g_blk_;
    size_t bytes_ = 0, ring_bytes_ = 0;
    DevBuf arena_;  // the weights and the K/V rings of the layers in one allocation (the driver pads each cudaMalloc)
    uint8_t* arena_cur_ = nullptr;
    size_t arena_rem_ = 0;
    int arena_misses_ = 0;  // buffers that did not fit the sized arena and were allocated alone
    ref::LiLiCorrLattice lat_;
    bool have_lat_ = false;
    bool stage_prof_ = false;  // TONA_DRAFT_PROF=2: ungraphed block with events between the stages
    std::vector<CudaEvent> ev_;
    std::vector<double> stage_ms_;
    int stage_n_ = 0, stage_i_ = 0;
};

}  // namespace tona::cuda
