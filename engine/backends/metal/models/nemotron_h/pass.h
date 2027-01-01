// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One forward pass of nb tokens of one nemotron_h_moe sequence (Bolt 74B-A9B), encoded into a command buffer: one
// residual stream, per block a norm, then Mamba-2, attention over every cached position (no RoPE, no gate) or the
// latent MoE with its shared expert, then the residual add. The order of operations follows
// engine/models/nemotron_h/ref/ref_nemotron_h.cpp NemotronHOracle::step. The products go through matmul.h, so every
// pass width gives bit-identical logits as on the Coder's path (pass.h).
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "backends/metal/attn_slice.h"
#include "backends/metal/device.h"
#include "backends/metal/matmul.h"
#include "backends/metal/weights.h"
#include "core/image_rows.h"
#include "models/nemotron_h/nemotron_h_moe.h"

namespace tona::metal::nh {

constexpr int BMAX = 8;  // tokens of a decode pass (backend::BMAX)
// Prefill attention tokens per dispatch, each slice its own command buffer (the Coder's ATTN_SLICE, pass.h)
constexpr uint32_t ATTN_SLICE = 512;

// The recurrent part of a sequence: per Mamba-2 layer its SSM state [heads][head dim][state] and conv window
struct Recurrent {
    std::vector<Buf> state, win;
};

// One slot: the recurrent part live, before the last pass of more than one token (backup) and at the save point;
// the in_proj rows of the last decode pass per Mamba-2 layer (commit(m < nb) replays them); K and V per attention
// layer
struct State {
    Recurrent live, backup, saved;
    std::vector<Buf> keep_zx;
    std::vector<Buf> kv_k, kv_v;  // [kv_cap][kv heads][head dim]
    int64_t kv_cap = 0;           // cells the planes hold now: a step of slot_kv.h, at most max_ctx
};

struct BatchSlot {
    State* st = nullptr;
    int64_t pos = 0;
    int row0 = 0, nb = 0;
};

struct PassIn {
    const int32_t* tokens = nullptr;
    int nb = 1;
    int64_t pos = 0;       // position of tokens[0]
    Buf logits;            // [nb][vocab]; no buffer: the LM head is skipped
    bool prefill = false;  // GEMMs and the prefill attention; nb up to the chunk
    const BatchSlot* batch = nullptr;
    int n_batch = 0;  // > 0: batched multi-sequence decode over batch[0..n_batch), sum(nb) == in.nb
    Buf feat_out;     // optional: [feat_n][n_feat * d] float (defaults to Pass's internal feat_ when feat_n > 0)
    int feat_t0 = 0;  // first token in [0, nb) to tap for DFlash
    int feat_n = 0;   // tokens to tap (0: disabled)
    bool split_backup = false;  // read recurrent state from live and write to backup (zero-blit speculative pass)
    const backend::ImageRows* image_rows = nullptr;
};

class Pass {
public:
    // cap: most tokens of one pass (BMAX for decode, the prefill chunk)
    Pass(Device& dev, Weights& w, const NemotronHMoeModel& m, int64_t max_ctx, int cap);
    void enable_feat_tap(const std::vector<int64_t>& feat_layers, int max_tap_rows);
    State make_state(int64_t cap);
    // The planes of st to cap cells, keeping the cells below live; back to cap cells, zeroed (slot_kv.h)
    void grow_kv(State& st, int64_t cap, int64_t live);
    void shrink_kv(State& st, int64_t cap);
    uint64_t kv_plane_bytes(uint64_t nkv, int64_t cells) const;  // one K or V plane of nkv values per cell
    uint64_t kv_planes_bytes(int64_t cells) const;               // all planes of one State
    void begin(id<MTLComputeCommandEncoder> enc, const PassIn& in);
    void layer(id<MTLComputeCommandEncoder> enc, State& st, const PassIn& in, uint32_t l);
    void finish(id<MTLComputeCommandEncoder> enc, const PassIn& in);
    // LM head of tokens [t0, t0 + n) of the last pass after finish (the final norm ran), into logits [n][vocab]
    void head(id<MTLComputeCommandEncoder> enc, int t0, int n, const Buf& logits);
    // After the backup was copied back: conv and scan of the first m tokens of the last pass again
    void replay_ssm(id<MTLComputeCommandEncoder> enc, State& st, int m);
    void copy_floats(id<MTLComputeCommandEncoder> enc, const Buf& src, const Buf& dst, uint32_t n);
    uint32_t layers() const { return h_.n_layer; }
    uint32_t d_model() const { return h_.d; }
    uint32_t n_feat() const { return n_feat_; }
    const Buf& feat_buf() const { return feat_; }
    Mat lm_head_mat() const { return w_.mat(m_.output()); }
    Mat tok_emb_mat() const { return w_.mat(m_.tok_embd()); }
    int cap() const { return cap_; }
    bool kv_fp16() const { return kv_fp16_; }
    bool kv_q8() const { return kv8_; }
    uint32_t router_nans() const { return (uint32_t)nan_.i32()[0]; }
    // Called before each long part ("attend" slice, "experts") of a prefill: returns the encoder to go on with
    std::function<id<MTLComputeCommandEncoder>(const char*)> split;
    uint64_t attend_pos = 0;
    uint32_t attend_tok = 0;
    AttnSliceSizer& attn_sizer() { return attn_sizer_; }

private:
    MvConfig mv_config() const;
    void mv(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, int nb);
    void scaled(Dispatch& d, T scale, const Buf& y, uint32_t n);
    void norm(Dispatch& d, T w, int nb);
    void norm_with_add(Dispatch& d, T w, int nb);
    void flush_add(Dispatch& d, int nb);
    void add(Dispatch& d, const Buf& to, const Buf& from, uint32_t n);
    void relu_sq(Dispatch& d, const Buf& x, uint32_t n);
    void copy_f32(Dispatch& d, const Buf& src, const Buf& dst, uint32_t n);
    void mamba2(Dispatch& d, const NemotronLayer& L, int i, State& st, const PassIn& in);
    struct SsmIn {
        Buf zx, out;
        int nb = 0;
    };
    void ssm_recur(Dispatch& d, const Mamba2Weights& w, int i, const Recurrent& r_in, Recurrent& r_out,
                   const SsmIn& in);
    void attention(Dispatch& d, const NemotronLayer& L, int i, State& st, const PassIn& in);
    void attention_kv(Dispatch& d, const NemotronLayer& L, int i, State& st, const PassIn& in);
    struct AttnSlice {
        State* st;
        int64_t pos;
        int nb;
        Buf q, out;
    };
    void attend_decode_one(Dispatch& d, uint32_t nkv, int i, const AttnSlice& s);
    void attend_decode(Dispatch& d, uint32_t nkv, int i, State& st, const PassIn& in);
    void moe(Dispatch& d, const NemotronLayer& L, int nb);
    void experts(Dispatch& d, const NemotronLayer& L, int nb);
    void part(Dispatch& d, const char* name) const {
        if (split) d.enc = split(name);
    }

    Device& dev_;
    Weights& w_;
    const NemotronHMoeModel& m_;
    const NemotronHparams& h_;
    int64_t max_ctx_;
    int cap_;
    uint32_t in_dim_ = 0, conv_dim_ = 0, ff_max_ = 0;
    bool gemm_ = false;  // the pass being encoded is a prefill
    MvConfig mvc_;       // the switches of the Coder's path (pass.h), read once
    AttnSliceSizer attn_sizer_;
    std::vector<int> slot_of_layer_;  // index into the Mamba-2 or the attention buffers of a State
    // Scratch [cap][...] per token
    Buf R_, xn_, y_, zx_, xbc_, ys_, q_, o_;
    Buf k_tmp_, v_tmp_;  // batched multi-sequence decode KV staging [BMAX][kv heads][head dim]
    Buf rlogits_, ids_, ew_, lat_, u_, eout_, mixed_, su_, so_;
    Buf tok_, nan_, goff_, perm_, glist_;
    // Decode attention: [token][head][part][hd | max | sum]; TONA_METAL_ATTN_GROUP (backends/metal/switches.h)
    Buf attn_part_;
    bool attn_group_ = true;
    bool attn_multi_ = true;
    bool attn_lazy_ = true;
    int attn_mb_ = BMAX;
    bool fuse_add_ = true;
    bool prefill_tiled_ = true;   // TONA_METAL_PREFILL_TILED (backends/metal/switches.h)
    bool moe_group_fast_ = true;  // TONA_METAL_MOE_GROUP_FAST (parallel simdgroup prefix scan)
    bool kv_fp16_ = false;        // TONA_METAL_KV_FP16 (IEEE half4 KV cache)
    // int8 planes (kernels/kv_q8.metal) in State::kv_k and kv_v, on the F16 path; TONA_KV_FORMAT=f16 turns it off
    bool kv8_ = false;
    enum class PendingAdd { None, AddY, AddYSo, AddYScaled };
    PendingAdd pending_add_ = PendingAdd::None;
    T pending_scale_{};
    uint32_t parts_cap_ = 0;
    std::vector<int> feat_idx_;  // DFlash feature slot per target layer (-1: not tapped)
    uint32_t n_feat_ = 0;
    Buf feat_;  // [max_tap_rows][n_feat * d] float
};

}  // namespace tona::metal::nh
