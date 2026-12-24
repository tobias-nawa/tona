// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One forward pass of nb tokens of Granite Docling V2 (500M and 2B) on Metal: dense GQA transformer with Granite muP
// scaling multipliers (embedding, residual, attention, logits), RMSNorm, 1D NeoX split-half RoPE, FP16/FP32 linear KV
// cache, SwiGLU FFN, and optional DeepStack visual residual injection.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "backends/metal/attn_slice.h"
#include "backends/metal/device.h"
#include "backends/metal/matmul.h"
#include "backends/metal/models/granite_docling/plan.h"
#include "backends/metal/weights.h"
#include "core/image_rows.h"
#include "models/granite_docling/granite_docling.h"

namespace tona::metal::gd {

constexpr int BMAX = 8;  // tokens of a decode pass (backend::BMAX)

struct State {
    std::vector<Buf> kv_k;
    std::vector<Buf> kv_v;
};

struct BatchSlot {
    State* st = nullptr;
    int64_t pos = 0;
    int row0 = 0;
    int nb = 0;
};

struct PassIn {
    const int32_t* tokens = nullptr;
    int nb = 1;
    int64_t pos = 0;
    Buf logits;            // [nb][vocab]; empty buffer skips LM head
    bool prefill = false;  // GEMMs; nb up to cap
    const BatchSlot* batch = nullptr;
    int n_batch = 0;                  // > 0: batched multi-sequence decode over batch[0..n_batch), sum(nb) == in.nb
    const float* host_emb = nullptr;  // optional pre-embedded [nb][d] (unscaled)
    const backend::ImageRows* image_rows = nullptr;  // optional virtual-token image row lookup
    const std::vector<Buf>* deepstack = nullptr;     // optional per-layer DeepStack GPU buffers [n_img][d]
    Buf img_slot;                                    // optional [nb] int32 image slot index (-1 for text)
};

class Pass {
public:
    Pass(Device& dev, Weights& w, const GraniteDoclingModel& m, int64_t max_ctx, int cap);
    State make_state();
    void begin(id<MTLComputeCommandEncoder> enc, const PassIn& in);
    void layer(id<MTLComputeCommandEncoder> enc, State& st, const PassIn& in, uint32_t l);
    void finish(id<MTLComputeCommandEncoder> enc, const PassIn& in);
    void head(id<MTLComputeCommandEncoder> enc, int t0, int n, const Buf& logits);

    uint32_t layers() const { return h_.n_layer; }
    int cap() const { return cap_; }
    bool kv_fp16() const { return kv_fp16_; }
    std::function<id<MTLComputeCommandEncoder>(const char*)> split;
    bool concurrent = false;
    uint64_t attend_pos = 0;
    uint32_t attend_tok = 0;
    AttnSliceSizer& attn_sizer() { return attn_sizer_; }

private:
    struct AttnSlice {
        State* st = nullptr;
        int64_t pos = 0;
        int nb = 0;
        Buf q, o;
    };

    MvConfig mv_config() const;
    void mv(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, int nb);
    void rms_norm(Dispatch& d, const Buf& x, T w, const Buf& y, int nb);
    void add_scaled_rms_norm(Dispatch& d, const Buf& a, T w, const Buf& y, int nb);
    void swiglu(Dispatch& d, const Buf& g, const Buf& u, uint32_t n);
    void write_positions(int64_t pos, int nb, int row0 = 0);
    void fill_embeddings(Dispatch& d, const PassIn& in);
    void fill_mixed_embeddings(const PassIn& in);
    void rope_and_kv(Dispatch& d, uint32_t l, State& st, const PassIn& in);
    void attend_decode_one(Dispatch& d, uint32_t l, const AttnSlice& s);
    void attend_decode(Dispatch& d, uint32_t l, State& st, const PassIn& in);
    void attend_prefill(Dispatch& d, uint32_t l, State& st, const PassIn& in);
    void attention(Dispatch& d, const GraniteDoclingLayer& L, uint32_t l, State& st, const PassIn& in);
    void ffn(Dispatch& d, const GraniteDoclingLayer& L, int nb);
    void part(Dispatch& d, const char* name) const {
        if (split) d.enc = split(name);
    }
    void bar(Dispatch& d) const {
        if (concurrent) [d.enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    Device& dev_;
    Weights& w_;
    const GraniteDoclingModel& m_;
    const GraniteDoclingHparams& h_;
    ScalingParams sc_;
    int64_t max_ctx_;
    int cap_;
    bool gemm_ = false;
    bool kv_fp16_ = true;
    bool attn_multi_ = true;
    int attn_mb_ = 4;
    MvConfig mvc_;
    AttnSliceSizer attn_sizer_;
    std::vector<double> inv_freq_;

    Buf R_, xn_, y_, q_, k_, v_, o_;
    Buf g_, u_;
    Buf attn_part_;
    Buf tok_, cs_, res_scale_;
};

}  // namespace tona::metal::gd
