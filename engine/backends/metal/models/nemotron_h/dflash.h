// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Metal DFlash drafter backbone for nemotron_h_moe (Bolt): feature inject (fc -> enc.output_norm -> per-slot g_p
// anchor ring + per-slot f16 SWA KV ring), 5-layer non-causal SWA GQA backbone with attention sinks and NVFP4 scales,
// and target LM head over mask slots 1..nb-1. Structure mirrors engine/cpu/dflash.cpp.
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/metal/device.h"
#include "backends/metal/matmul.h"
#include "backends/metal/weights.h"
#include "gguf/gguf.h"
#include "models/binder.h"
#include "models/nemotron_h/nemotron_h_moe.h"

namespace tona::metal::nh {

struct DFlashSlot {
    std::vector<Buf> ring_k, ring_v;              // [n_layer][ring_kv * n_kv * hd] half
    std::vector<Buf> saved_ring_k, saved_ring_v;  // save point copies
    Buf g_ring, saved_g_ring;                     // [block_size + 1][d] float (anchor context ring)
    Buf feat_keep;                                // [BMAX][n_feat * d] float (tapped decode features)
};

struct DFlashInjectIn {
    Buf feat;        // [m][n_feat * d] float
    int64_t p0 = 0;  // absolute position of feat[0]
    int m = 0;       // number of tokens to inject
    bool gemm = false;
};

struct DFlashForwardIn {
    const float* emb = nullptr;  // [nb][d] host embeddings
    int64_t pos = 0;             // position of block token 0
    int nb = 0;                  // block size (anchor + masks)
    Mat lm_head;                 // target LM head matrix
};

class DFlashPass {
public:
    DFlashPass(Device& dev, Weights& w, const Gguf& g, const NemotronHMoeModel& m, int64_t max_ctx);

    DFlashSlot make_slot() const;
    void reset_slot(DFlashSlot& s) const;
    void save_slot(id<MTLCommandBuffer> cb, const DFlashSlot& s) const;
    void load_slot(id<MTLCommandBuffer> cb, DFlashSlot& s) const;
    size_t dring_bytes() const { return dring_bytes_; }
    void stash_slot(const DFlashSlot& s, uint8_t* dst) const;
    void unstash_slot(DFlashSlot& s, const uint8_t* src) const;

    void inject(id<MTLComputeCommandEncoder> enc, DFlashSlot& slot, const DFlashInjectIn& in);
    void forward(id<MTLComputeCommandEncoder> enc, const DFlashSlot& slot, const DFlashForwardIn& in);

    const std::vector<int64_t>& target_layers() const { return target_layers_; }
    int block_size() const { return block_size_; }
    int64_t swa() const { return n_swa_; }
    int64_t d_model() const { return d_; }
    int64_t n_layer() const { return (int64_t)layers_.size(); }
    float eps() const { return eps_; }
    bool has_lilicorr() const { return has_lilicorr_; }
    uint32_t g_ring_rows() const { return g_ring_rows_; }

    const Buf& logits_buf() const { return logits_; }
    Buf hidden_buf() const { return dh_.at((uint64_t)d_ * 4); }
    Buf anchor_buf(const DFlashSlot& s, int64_t pos) const {
        return s.g_ring.at((uint64_t)((pos % g_ring_rows_) * d_) * 4);
    }
    const float* logits() const { return logits_.f32(); }
    const float* gate() const { return gate_.b ? gate_.f32() : nullptr; }
    const float* hidden() const { return hidden_buf().f32(); }
    const float* anchor(const DFlashSlot& s, int64_t pos) const { return anchor_buf(s, pos).f32(); }
    Binder& binder() { return *binder_; }
    void finalize_binding();

private:
    struct Layer {
        T attn_norm = nullptr, q = nullptr, k = nullptr, v = nullptr, o = nullptr;
        T q_norm = nullptr, k_norm = nullptr, attn_sinks = nullptr, ffn_norm = nullptr;
        T gate = nullptr, up = nullptr, down = nullptr;
        T attn_conv_base = nullptr, attn_conv_proj = nullptr;
        T ffn_conv_base = nullptr, ffn_conv_proj = nullptr;
        T q_scale = nullptr, k_scale = nullptr, v_scale = nullptr, o_scale = nullptr;
        T gate_scale = nullptr, up_scale = nullptr, down_scale = nullptr;
    };

    struct DfMat {
        T w = nullptr;
        T scale = nullptr;
        bool gemm = false;
    };
    struct DfConv {
        T base = nullptr;
        uint32_t side = 0, add_res = 0;
        int nb = 0;
    };
    void read_hparams(const Gguf& g, int64_t max_ctx, int64_t target_d);
    void bind_tensors(const Gguf& g);
    void alloc_scratch();
    void fill_rope_cs(const Buf& cs, int64_t p0, int n) const;
    void mv(Dispatch& d, const DfMat& m, const Buf& x, const Buf& y, int nb);
    void rms(Dispatch& d, const Buf& x, const Buf& y, T w, int nb);
    void conv(Dispatch& d, const Buf& x, const Buf& out, const DfConv& c);
    void layer_attn(Dispatch& d, const Layer& L, const DFlashSlot& slot, int l, int64_t pos, int nb);
    void layer_ffn(Dispatch& d, const Layer& L, int nb);

    Device& dev_;
    Weights& w_;
    uint32_t vocab_ = 0;
    int64_t d_ = 0, n_head_ = 0, n_kv_ = 0, hd_ = 0, ff_ = 0, n_swa_ = 0, group_ = 0, rank_ = 0;
    int block_size_ = 8;
    uint32_t ring_kv_ = 0, g_ring_rows_ = 0, inj_cap_ = 256, cs_inj_cap_ = 0;
    float eps_ = 1e-6f, rope_base_ = 10000.0f;
    bool has_lilicorr_ = false;
    size_t dring_bytes_ = 0, kv_layer_bytes_ = 0, g_ring_bytes_ = 0;
    std::vector<int64_t> target_layers_;
    std::unique_ptr<Binder> binder_;
    T fc_ = nullptr, fc_scale_ = nullptr, enc_norm_ = nullptr, out_norm_ = nullptr, sel_hidden_ = nullptr;
    std::vector<Layer> layers_;
    MvConfig mvc_;

    // Inject scratch ([inj_cap_][...]) and block scratch ([BMAX][...])
    Buf g_inj_, k_inj_, v_inj_, cs_inj_;
    Buf dx_, dh_, dh2_, ddyn_, dq_, dk_, dv_, do_, da_, dfg_, dfu_, cs_blk_, attn_part_;
    Buf logits_, gate_, dummy_sinks_;
};

}  // namespace tona::metal::nh
