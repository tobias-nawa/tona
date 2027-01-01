// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One forward pass of nb tokens of one qwen35moe sequence (Ornith 1.5 35B-A3B), encoded into a command buffer: one
// residual stream; per layer a norm, gated DeltaNet or gated attention over every cached position, the residual add,
// a norm, the routed MoE with its gated shared expert and the residual add. The order of operations follows
// engine/models/qwen35moe/ref/ref_qwen35moe.cpp Qwen35MoeOracle::step. The products go through matmul.h, so every pass
// width gives bit-identical logits as on the Coder's path (pass.h).
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "backends/metal/attn_slice.h"
#include "backends/metal/device.h"
#include "backends/metal/matmul.h"
#include "backends/metal/weights.h"
#include "core/image_rows.h"
#include "models/qwen35moe/qwen35moe.h"

namespace tona::metal::q35 {

constexpr int BMAX = 8;  // tokens of a decode pass (backend::BMAX)
// Prefill attention tokens per dispatch, each slice its own command buffer (the Coder's ATTN_SLICE, pass.h)
constexpr uint32_t ATTN_SLICE = 512;

// The recurrent part of a sequence: per DeltaNet layer its state [v heads][128][128] and conv window
struct Recurrent {
    std::vector<Buf> state, win;
};

// One slot: the recurrent part live, before the last pass of more than one token (backup) and at the save point;
// the inputs of the last decode pass's recurrence (commit(m < nb) replays them); K and V per attention layer
struct State {
    Recurrent live, backup, saved;
    std::vector<Buf> keep_qkv, keep_alpha, keep_beta;
    std::vector<Buf> kv_k, kv_v;  // [kv_cap + 8][kv heads][head dim]
    int64_t kv_cap = 0;           // cells the planes hold now: a step of slot_kv.h, at most max_ctx
};

struct BatchSlot {
    State* st = nullptr;
    int64_t pos = 0;
    int row0 = 0, nb = 0;
    int64_t rope_delta = 0;
};

struct PassIn {
    const int32_t* tokens = nullptr;
    int nb = 1;
    int64_t pos = 0;       // position of tokens[0]
    Buf logits;            // [nb][vocab]; no buffer: the LM head is skipped
    bool prefill = false;  // GEMMs and tiled attention; nb up to the chunk
    const BatchSlot* batch = nullptr;
    int n_batch = 0;            // > 0: batched multi-sequence decode over batch[0..n_batch), sum(nb) == in.nb
    bool split_backup = false;  // read recurrent state from live and write to backup (zero-blit speculative pass)
    int64_t rope_delta = 0;     // M-RoPE: RoPE position minus cache index after an image
    const backend::ImageRows* image_rows = nullptr;
};

// One pass of the MTP layer (blk.<n_layer>, engine/backends/hip/models/qwen35moe/mtp.cpp): entries [pos, pos + nb). The
// caller writes e (the token's embedding) and hin (the target's h, 0: unknown) per entry first. kv_only: only K and V
// of the layer; otherwise R after the layer is the h of the next step and logits holds the truncated LM head of the
// last entry.
struct MtpIn {
    int nb = 1;
    int64_t pos = 0;
    bool kv_only = false;
    bool prefill = false;  // GEMMs, KV only, nb up to mtp_part()
    int64_t rope_delta = 0;
    const backend::ImageRows* image_rows = nullptr;
};

struct MtpBufs {
    Buf e, hin, x, R;  // per entry: embedding, target h, [enorm(e) | hnorm(h)], the layer's own residual stream
    Mat head;          // rows of the target's LM head (MtpVocab)
    Buf logits;        // [rows] of the truncated head
    Buf rows, pick_part, pick_out, pick_done;  // the pick on the GPU (kernels/mtp_pick.metal); no pick_out: on the host
};

class Pass {
public:
    // cap: most tokens of one pass (BMAX for decode, the prefill chunk); mtp: build the MTP layer's buffers
    Pass(Device& dev, Weights& w, const Qwen35MoeModel& m, int64_t max_ctx, int cap, bool mtp);
    State make_state(int64_t cap);
    // The planes of st to cap cells, keeping the cells below live; back to cap cells, zeroed (slot_kv.h)
    void grow_kv(State& st, int64_t cap, int64_t live);
    void shrink_kv(State& st, int64_t cap);
    uint64_t kv_plane_bytes(int64_t cells) const;  // one K or V plane of that many cells, with the prefill slack
    void begin(id<MTLComputeCommandEncoder> enc, const PassIn& in);
    void layer(id<MTLComputeCommandEncoder> enc, State& st, const PassIn& in, uint32_t l);
    void finish(id<MTLComputeCommandEncoder> enc, const PassIn& in);
    // LM head of tokens [t0, t0 + n) of the last pass after finish (the final norm ran), into logits [n][vocab]
    void head(id<MTLComputeCommandEncoder> enc, int t0, int n, const Buf& logits);
    // After the backup was copied back: the DeltaNet recurrence of the first m tokens of the last pass again
    void replay_dn(id<MTLComputeCommandEncoder> enc, State& st, int m);
    uint32_t layers() const { return h_.n_layer; }
    int cap() const { return cap_; }
    bool kv_fp16() const { return kv_fp16_; }
    bool kv_q8() const { return kv8_; }
    uint32_t router_nans() const { return (uint32_t)nan_.i32()[0]; }
    // MTP layer (pass_mtp.mm); its K and V are the last attention slot of a State, never stashed
    void mtp(id<MTLComputeCommandEncoder> enc, State& st, const MtpIn& in);
    MtpBufs& mtp_bufs() { return mb_; }
    const MtpBufs& mtp_bufs() const { return mb_; }
    int mtp_part() const { return cap_; }
    const Buf& residual() const { return R_; }  // the target's h of each token of the last pass, before the final norm
    // Called before each long part ("attend" slice, "experts") of a prefill: returns the encoder to go on with
    std::function<id<MTLComputeCommandEncoder>(const char*)> split;
    bool concurrent = false;
    uint64_t attend_pos = 0;
    uint32_t attend_tok = 0;
    AttnSliceSizer& attn_sizer() { return attn_sizer_; }

private:
    void bar(Dispatch& d) const {
        if (concurrent) [d.enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    struct DnIn {
        Buf qkv, alpha, beta;
        int nb = 0;
        Buf out;
    };
    MvConfig mv_config() const;
    void mv(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, int nb);
    void norm(Dispatch& d, T w, const Buf& out, int nb);
    void norm_with_add(Dispatch& d, T w, const Buf& out, int nb);
    void add_rms(Dispatch& d, T w, const Buf& out, int nb);
    void add(Dispatch& d, int nb);
    void swiglu(Dispatch& d, const Buf& g, const Buf& u, uint32_t n);
    void copy_f32(Dispatch& d, const Buf& src, const Buf& dst, uint32_t n);
    void deltanet(Dispatch& d, const Qwen35Layer& L, int i, State& st, const PassIn& in);
    void dn_recur(Dispatch& d, const DeltaNetWeights& w, int i, const Recurrent& r_in, Recurrent& r_out,
                  const DnIn& in);
    void attention(Dispatch& d, const Qwen35Layer& L, int i, State& st, const PassIn& in);
    // K (normed, roped) and V of the pass's tokens into the cache of attention slot i
    void attention_kv(Dispatch& d, const GatedAttentionWeights& w, int i, State& st, const PassIn& in);
    struct AttnSlice {
        State* st = nullptr;
        int64_t pos = 0;
        int nb = 0;
        Buf q, out;
    };
    void attend_decode(Dispatch& d, int i, State& st, const PassIn& in);
    void attend_decode_one(Dispatch& d, int i, const AttnSlice& s);
    void attend_prefill(Dispatch& d, int i, State& st, const PassIn& in);
    struct PosSpec {
        int64_t pos = 0;
        int nb = 0, row0 = 0;
        int64_t rope_delta = 0;
        const backend::ImageRows* image_rows = nullptr;
    };
    void moe(Dispatch& d, const MoeWeights& w, int nb);
    void write_positions(const PosSpec& ps);
    void fill_mixed_embeddings(const PassIn& in);
    void part(Dispatch& d, const char* name) const {
        if (split) d.enc = split(name);
    }

    Device& dev_;
    Weights& w_;
    const Qwen35MoeModel& m_;
    const Qwen35Hparams& h_;
    int64_t max_ctx_;
    int cap_;
    bool gemm_ = false;  // the pass being encoded is a prefill
    MvConfig mvc_;       // the switches of the Coder's path (pass.h), read once
    AttnSliceSizer attn_sizer_;
    std::vector<int> slot_of_layer_;  // index into the DeltaNet or the attention buffers of a State
    // Scratch [cap][...] per token
    Buf R_, xn_, y_, qkv_, z_, alpha_, beta_, conv_, o_, qfull_, k_tmp_, v_tmp_;
    Buf rlogits_, ids_, ew_, g_, u_, eout_, sg_, su_, so_, gd_;
    Buf tok_, cs_pos_, nan_, goff_, perm_, glist_;
    // Decode attention: [token][head][part][hd | max | sum]; TONA_METAL_ATTN_GROUP (backends/metal/switches.h)
    Buf attn_part_;
    bool attn_group_ = true;
    bool attn_multi_ = true;
    bool attn_lazy_ = true;
    int attn_mb_ = 4;
    bool fuse_add_ = true;
    bool pending_add_ = false;
    bool prefill_tiled_ = true;   // TONA_METAL_PREFILL_TILED (backends/metal/switches.h)
    bool moe_group_fast_ = true;  // TONA_METAL_MOE_GROUP_FAST (parallel simdgroup prefix scan)
    bool kv_fp16_ = false;        // TONA_METAL_KV_FP16 (IEEE half4 KV cache)
    // int8 planes (kernels/kv_q8.metal) in State::kv_k and kv_v, on the F16 path; TONA_KV_FORMAT=f16 turns it off
    bool kv8_ = false;
    Buf bits_;  // prefill attention fallback: every block selected (attend_t)
    uint32_t parts_cap_ = 0;
    int mtp_kv_ = -1;  // attention slot of the MTP layer; -1: none
    MtpBufs mb_;
};

}  // namespace tona::metal::q35
