// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One forward pass of Inkling-2-Mini (inkling2_loop) on Metal, encoded onto a command encoder. Runs the visit list of
// Inkling2Hparams::schedule() (prelude, loop_count core passes with cross-pass controllers, postlude).
#pragma once
#include <cstdint>
#include <vector>

#include "backends/metal/device.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/matmul.h"
#include "backends/metal/models/inkling2/kv_step.h"
#include "backends/metal/weights.h"
#include "core/image_rows.h"
#include "models/inkling/inkling2_loop.h"

namespace tona::metal::ink {

inline constexpr int BMAX = 8;

struct RingState {
    std::vector<Buf> local_kv;  // per local visit: rcap * 2 * nkv * hd halfs
    std::vector<Buf> hist_k;    // per visit: hcap * nkv * hd floats
    std::vector<Buf> hist_v;    // per visit: hcap * nkv * hd floats
    std::vector<Buf> hist_o;    // per visit: hcap * d floats
    std::vector<Buf> hist_f;    // per visit: hcap * d floats
};

struct State {
    RingState live;
    RingState saved;
    std::vector<Buf>
        global_kv;       // per global visit: kv_cap rows of kv_visit_row_bytes (halfs, or int8/int4 with scales)
    int64_t kv_cap = 0;  // rows per global visit: grows in steps up to max_ctx between passes (kv_step.mm)
};

struct BatchSlot {
    State* st = nullptr;
    int64_t pos = 0;
    int row0 = 0;
    int nb = 0;
};

struct PassIn {
    const int32_t* tokens = nullptr;
    int nb = 0;
    int64_t pos = 0;
    Buf logits;
    bool prefill = false;
    const BatchSlot* batch = nullptr;
    int n_batch = 0;
    const backend::ImageRows* image_rows = nullptr;
};

struct Slice {
    State* st = nullptr;
    int64_t pos = 0;
    int nb = 0;
    int row0 = 0;
};

struct DepthOp {
    Buf blocks, cur, out;
    T query = nullptr;
    uint32_t n_blk = 0, nq = 1;
    int nb = 0;
};

struct ConvOp {
    Buf x, y;
    T w = nullptr;
    const Buf* dyn = nullptr;
    std::vector<Buf> RingState::* ring = nullptr;
    uint32_t slot = 0, ch = 0, n_heads = 0;
};

class Pass {
public:
    Pass(Device& dev, Weights& w, const Inkling2LoopModel& m, int64_t max_ctx, int cap);
    State make_state();
    uint64_t kv_visit_bytes(int64_t rows) const;
    // Rows of every global visit to cap, keeping the first `live`: one visit after the other, so the extra peak is one
    // visit's new buffer. A failed allocation throws; the visits before it keep their larger rows
    void grow_kv(State& s, int64_t cap, int64_t live);
    void shrink_kv(State& s, int64_t cap);  // back to cap rows, zeroed

    void begin(id<MTLComputeCommandEncoder> enc, const PassIn& in);
    void visit(id<MTLComputeCommandEncoder> enc, State& st, const PassIn& in, uint32_t vi);
    void finish(id<MTLComputeCommandEncoder> enc, const PassIn& in);
    void head(id<MTLComputeCommandEncoder> enc, int t0, int n, const Buf& logits);

    uint32_t visits() const { return (uint32_t)sched_.size(); }
    uint32_t rcap() const { return rcap_; }
    uint32_t hcap() const { return hcap_; }
    uint32_t router_nans() const { return (uint32_t)nan_.i32()[0]; }
    void set_feat_targets(const std::vector<int64_t>& tl);
    const Buf& feat_buf() const { return feat_buf_; }
    Mat lm_head() const { return w_.mat(m_.output()); }
    bool concurrent = false;

private:
    void bar(Dispatch& d) const {
        if (concurrent) [d.enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    MvConfig mv_config() const {
        MvConfig c = mvc_;
        c.gemm = gemm_;
        return c;
    }
    void capture_feat(Dispatch& d, int visit_idx, const Buf& src, int nb);
    void mv(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, int nb) { metal::mv(d, mv_config(), w, x, y, nb); }
    void copy(Dispatch& d, const Buf& src, const Buf& dst, uint32_t n);
    void add(Dispatch& d, const Buf& a, const Buf& b, const Buf& dst, uint32_t n);
    void depth_mix(Dispatch& d, const DepthOp& op);
    void controller(Dispatch& d, const Inkling2Loop& lp, int c, const Buf& cur, const Buf& msg, int nb);
    void conv_run(Dispatch& d, State& st, const PassIn& in, const ConvOp& op);
    void conv_commit(Dispatch& d, State& st, const PassIn& in, const ConvOp& op);
    void conv_all(Dispatch& d, State& st, const PassIn& in, const ConvOp& op);
    void attn_inputs(Dispatch& d, const Inkling2Layer& L, const Inkling2Visit& v, int nb);
    void attn_step(Dispatch& d, State& st, const PassIn& in, const Inkling2Layer& L, const Inkling2Visit& v);
    void attend_all(Dispatch& d, State& st, const PassIn& in, const Inkling2Layer& L, uint32_t slot);
    void attend_slice(Dispatch& d, const Inkling2Layer& L, int kvi, const Buf& rb, bool tiled_pf, const Slice& s);
    void moe(Dispatch& d, const MoeWeights& w, int nb);
    void softcap(Dispatch& d, const Buf& src, const Buf& dst, int nb) {
        const InklingSoftcapParams p{h_.vocab, h_.vocab_real, (uint32_t)nb, h_.final_softcap};
        d.run("inkling_softcap", {src, dst}, p, MTLSizeMake(((uint64_t)nb * h_.vocab_real + 255) / 256, 1, 1),
              MTLSizeMake(256, 1, 1));
    }
    void write_tau(int64_t pos, int nb, int row0 = 0);

    Device& dev_;
    Weights& w_;
    const Inkling2LoopModel& m_;
    Inkling2Hparams h_;
    std::vector<Inkling2Visit> sched_;
    std::vector<int> kv_idx_;
    int64_t max_ctx_ = 0;
    int cap_ = 0;
    uint32_t rcap_ = 0, hcap_ = 0, max_blk_ = 0;
    uint32_t n_blocks_ = 0, prelude_blocks_ = 0, bank_n_ = 0;
    MvConfig mvc_;
    bool gemm_ = false;
    bool moe_group_fast_ = true;
    bool attn_splitk_ = true;
    uint32_t kv_bits_ = 0;  // bits per value of the global visits' quantized rows, 8 or 4; 0: F16 (kv_format.h)

    // Scratch buffers
    Buf cur_, prelude_, bank_out_, blocks_, bank_, msgs_, ain_, xn_;
    Buf ctrl_in_, ctrl_gate_, ctrl_gain_, ctrl_forget_;
    Buf q_, k_raw_, v_raw_, k_, v_, kd_, vd_, r_, sink_, o_, gate_, attn_raw_, attn_out_, ffn_inp_, ffn_in_, ffn_out_;
    Buf rlogits_, ids_, ew_, gu_, act_, eout_, moe_raw_;
    Buf tok_, tau_, nan_, goff_, perm_, glist_, attn_part_;
    std::vector<int64_t> feat_targets_;
    Buf feat_buf_, logits_pad_;
};

}  // namespace tona::metal::ink
