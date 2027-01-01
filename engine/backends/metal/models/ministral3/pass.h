// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One forward pass of nb tokens of one mistral3 (Ministral 3 14B Instruct) sequence, encoded into a command buffer:
// 40-layer pure dense GQA transformer with RMSNorm (fused with residual add), NORM interleaved YaRN RoPE + Llama-4
// query temperature scaling, FP16 (or FP32) linear KV cache, grouped decode attention, tiled prefill attention, and
// SwiGLU FFN. Order of operations follows engine/models/ministral3/ref/ref_ministral3.cpp Mistral3Oracle::step.
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "backends/metal/attn_slice.h"
#include "backends/metal/device.h"
#include "backends/metal/matmul.h"
#include "backends/metal/weights.h"
#include "core/image_rows.h"
#include "models/ministral3/ministral3.h"

namespace tona::metal::m3 {

constexpr int BMAX = 8;  // tokens of a decode pass (backend::BMAX)

// One slot: linear K/V cache per layer ([max_ctx][n_head_kv * head_dim], half if kv_fp16 else float)
struct State {
    std::vector<Buf> kv_k;
    std::vector<Buf> kv_v;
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
    const backend::ImageRows* image_rows = nullptr;
};

class Pass {
public:
    Pass(Device& dev, Weights& w, const Mistral3Model& m, int64_t max_ctx, int cap);
    State make_state();
    void begin(id<MTLComputeCommandEncoder> enc, const PassIn& in);
    void layer(id<MTLComputeCommandEncoder> enc, State& st, const PassIn& in, uint32_t l);
    void finish(id<MTLComputeCommandEncoder> enc, const PassIn& in);
    void head(id<MTLComputeCommandEncoder> enc, int t0, int n, const Buf& logits);

    uint32_t layers() const { return h_.n_layer; }
    int cap() const { return cap_; }
    bool kv_fp16() const { return kv_fp16_; }
    bool kv_int8() const { return kv8_; }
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
    void add_rms_norm(Dispatch& d, const Buf& a, T w, const Buf& y, int nb);
    void swiglu(Dispatch& d, const Buf& g, const Buf& u, uint32_t n);
    void write_positions(int64_t pos, int nb, int row0 = 0);
    void rope_and_kv(Dispatch& d, uint32_t l, State& st, const PassIn& in);
    void commit_kv8(Dispatch& d, uint32_t l, State& st, const PassIn& in);
    void dequantize_kv8(Dispatch& d, const Buf& rows, uint64_t cells);
    void attend_decode_one(Dispatch& d, uint32_t l, const AttnSlice& s);
    void attend_decode(Dispatch& d, uint32_t l, State& st, const PassIn& in);
    void attention(Dispatch& d, const Mistral3Layer& L, uint32_t l, State& st, const PassIn& in);
    void ffn(Dispatch& d, const Mistral3Layer& L, int nb);
    void part(Dispatch& d, const char* name) const {
        if (split) d.enc = split(name);
    }
    void bar(Dispatch& d) const {
        if (concurrent) [d.enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    Device& dev_;
    Weights& w_;
    const Mistral3Model& m_;
    const Mistral3Hparams& h_;
    int64_t max_ctx_;
    int cap_;
    bool gemm_ = false;
    bool kv_fp16_ = true;
    bool kv8_ = false;  // int8 rows (models/kv_int8.h) in State::kv_k, kv_v unused; TONA_KV_FORMAT=f16 turns it off
    bool attn_multi_ = true;
    int attn_mb_ = 4;
    MvConfig mvc_;
    AttnSliceSizer attn_sizer_;
    std::vector<double> inv_freq_;

    // Scratch buffers [cap][...]
    Buf R_, xn_, y_, q_, k_, v_, o_;
    Buf g_, u_;
    Buf attn_part_;
    Buf ks8_, vs8_;    // int8 cache: K and V of the pass as float after RoPE, the input of m3_kv8_commit
    Buf kf16_, vf16_;  // int8 cache: one layer as F16 [max_ctx][nkv * hd], the input of the prefill attention
    Buf tok_, cs_q_, cs_k_, qscale_;
};

}  // namespace tona::metal::m3
