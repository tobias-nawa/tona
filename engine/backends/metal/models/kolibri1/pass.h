// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One forward pass of nb tokens of one kolibri1 sequence (Kolibri 1.1, 75B-A3.4B), encoded into a command buffer:
// sandwich RMSNorm around every attention and FFN/MoE block, 40 sliding-window (513) RoPE attention layers over f16
// ring caches, 10 NoPE token-level indexed sparse attention layers over shared NVFP4 K/V caches with exact raw-mean
// block-16 summaries, 2 leading dense SwiGLU FFN layers, and 48 raw-logit sigmoid+bias MoE layers with ungated shared
// experts. Order of operations follows engine/models/kolibri1/ref/ref_kolibri1.cpp Kolibri1Oracle::step.
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "backends/metal/device.h"
#include "backends/metal/matmul.h"
#include "backends/metal/weights.h"
#include "models/kolibri1/kolibri1.h"

namespace tona::metal::kol {

constexpr int BMAX = 8;  // tokens of a decode pass (backend::BMAX)

// Saveable ring buffers of one slot (sliding-window f16 rings + sparse raw_k0 rings for exact block-16 summaries)
struct RingState {
    std::vector<Buf> slide_ring;  // per sliding layer: [rcap][2 * nkv][128] half
    std::vector<Buf> raw_k0;      // per KV-owning sparse layer: [raw_cap][128] float
};

// One slot: live and saved rings, plus linear NVFP4 K/V and block-16 summaries for KV-owning sparse layers
struct State {
    RingState live, saved;
    std::vector<Buf> kv_nvfp4;  // per KV-owning sparse layer: [max_ctx][2 * nkv * 72] uchar
    std::vector<Buf> blk_sum;   // per KV-owning sparse layer: [max_blk][72] uchar
};

struct BatchSlot {
    State* st = nullptr;
    int64_t pos = 0;
    int row0 = 0, nb = 0;
};

struct PassIn {
    const int32_t* tokens = nullptr;
    int nb = 1;
    int64_t pos = 0;
    Buf logits;            // [nb][vocab]; empty buffer skips LM head
    bool prefill = false;  // GEMMs; nb up to cap
    const BatchSlot* batch = nullptr;
    int n_batch = 0;  // > 0: batched multi-sequence decode over batch[0..n_batch), sum(nb) == in.nb
};

class Pass {
public:
    Pass(Device& dev, Weights& w, const Kolibri1Model& m, int64_t max_ctx, int cap);
    State make_state();
    void begin(id<MTLComputeCommandEncoder> enc, const PassIn& in);
    void layer(id<MTLComputeCommandEncoder> enc, State& st, const PassIn& in, uint32_t l);
    void finish(id<MTLComputeCommandEncoder> enc, const PassIn& in);
    void head(id<MTLComputeCommandEncoder> enc, int t0, int n, const Buf& logits);

    uint32_t layers() const { return h_.n_layer; }
    int cap() const { return cap_; }
    uint32_t rcap() const { return rcap_; }
    uint32_t raw_cap() const { return raw_cap_; }
    uint32_t max_blk() const { return max_blk_; }
    uint32_t router_nans() const { return (uint32_t)nan_.i32()[0]; }
    std::function<id<MTLComputeCommandEncoder>(const char*)> split;
    bool prof_parts = false;
    bool concurrent = false;

private:
    struct AttnSlice {
        State* st = nullptr;
        int64_t pos = 0;
        int nb = 0;
        int row0 = 0;
    };

    MvConfig mv_config() const;
    void mv(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, int nb);
    void sandwich(Dispatch& d, T w_post, T w_next, int nb);
    void swiglu(Dispatch& d, const Buf& g, const Buf& u, uint32_t n);
    void write_positions(int64_t pos, int nb, int row0 = 0);
    void sliding(Dispatch& d, const Kolibri1Layer& L, uint32_t l, State& st, const PassIn& in);
    void sliding_one(Dispatch& d, int slot_i, const AttnSlice& s);
    void sparse(Dispatch& d, const Kolibri1Layer& L, uint32_t l, State& st, const PassIn& in);
    void sparse_one(Dispatch& d, uint32_t l, int kv_i, const AttnSlice& s);
    void dense_ffn(Dispatch& d, const Kolibri1Layer& L, int nb);
    void moe(Dispatch& d, const MoeWeights& w, int nb);
    void part(Dispatch& d, const char* name) const {
        if (split) d.enc = split(name);
    }
    void ppart(Dispatch& d, const char* name) const {
        if (prof_parts && split) d.enc = split(name);
    }
    void bar(Dispatch& d) const {
        if (concurrent) [d.enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    Device& dev_;
    Weights& w_;
    const Kolibri1Model& m_;
    const Kolibri1Hparams& h_;
    int64_t max_ctx_;
    int cap_;
    uint32_t rcap_ = 0, raw_cap_ = 0, max_blk_ = 0, max_cells_ = 0, n_route_ = 0;
    bool gemm_ = false;
    bool moe_group_fast_ = true;
    MvConfig mvc_;
    std::vector<int> slide_slot_;   // layer l -> index in RingState::slide_ring (-1 if sparse)
    std::vector<int> sparse_slot_;  // layer l -> index in State::kv_nvfp4 of kv_source[l] (-1 if sliding)

    // Scratch buffers [cap][...]
    Buf R_, xn_, y_, q_, k_, v_, o_;
    Buf dg_, du_;
    Buf rlogits_, ids_, ew_, g_, u_, eout_, sg_, su_, so_;
    Buf tok_, cs_pos_, nan_, goff_, perm_, glist_;
    // Sparse indexer scratch [cap][...] (scores_ capped to [score_batch_][max_ctx_]) and split-K decode attention
    Buf q_route_, pool_mask_, scores_, cells_, n_cells_, attn_part_;
    uint32_t slide_parts_ = 1, sparse_parts_ = 1, score_batch_ = 1;
};

}  // namespace tona::metal::kol
