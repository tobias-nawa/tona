// One visit of a layer in gpu::inkling::Forward for the T_ tokens of a call: depth mix and controllers, attention, the
// residual rule of the blocks, the MoE. Order and arithmetic as ref::Inkling2Oracle::layer.
#include <algorithm>
#include <stdexcept>
#include <vector>

#include "gpu/forward_util.h"
#include "gpu/inkling/chains.h"
#include "gpu/inkling/forward.h"
#include "gpu/inkling/kernels.h"
#include "gpu/inkling/prof.h"
#include "gpu/ops.h"

namespace tona::gpu::inkling {

namespace {

constexpr float kCtrlEps = 1e-6f;  // the controller's RMS norms (ref::controller)
constexpr int kRingLimit = 12;     // as forward.hip: block states per token

}  // namespace

// cur <- cur - tanh(forget) cur + tanh(gain) msg, gates from down(rmsnorm([cur; msg])); msg of token t at t * 4 d
void Forward::control(const Ctrl& c, float* cur, const float* msg) {
    const int d = (int)h_.d;
    if (decoding_ && (fuse_ & kFuseCtl2) && c.down.type == 30 && c.gain.type == 30 && c.forget.type == 30 &&
        ctl_fused_supported((int)h_.gate_rank)) {  // five launches become two
        ctl_fused({cur, ctl_gate_, msg, (const uint16_t*)c.down.w, (const uint16_t*)c.gain.w,
                   (const uint16_t*)c.forget.w, d, (int)h_.gate_rank, kCtrlEps},
                  st_);
        prof_->mark("c_fused");
        return;
    }
    if (decoding_ && (fuse_ & kFuseCtrl)) {  // one token: both norms in one launch, the mix in place
        ctl_norm({cur, msg, ctl_in_, d, kCtrlEps}, st_);
        prof_->mark("c_norm");
        mm(c.down, ctl_in_, ctl_gate_);
        prof_->mark("c_down");
        mm(c.gain, ctl_gate_, ctl_gain_);
        mm(c.forget, ctl_gate_, ctl_forget_);
        prof_->mark("c_gain_forget");
        controller_mix({cur, msg, ctl_gain_, ctl_forget_, cur, d, 1, 4 * d}, st_);
        prof_->mark("c_mix");
        return;
    }
    concat_rows({cur, msg, 4 * d, ctl_in_, d, T_}, st_);
    rms_rows({ctl_in_, nullptr, ctl_in_, 2 * T_, d, kCtrlEps}, st_);
    prof_->mark("c_norm");
    mm(c.down, ctl_in_, ctl_gate_);
    prof_->mark("c_down");
    mm(c.gain, ctl_gate_, ctl_gain_);
    mm(c.forget, ctl_gate_, ctl_forget_);
    prof_->mark("c_gain_forget");
    controller_mix({cur, msg, ctl_gain_, ctl_forget_, ctl_out_, d, T_, 4 * d}, st_);
    copy_d2d(cur, ctl_out_, (size_t)T_ * d);
    prof_->mark("c_mix");
}

// Without messages the inputs are the depth mix's rows, normed straight into in_ (no copy of the mix first)
void Forward::norm_mixed(const DevLayer& L, uint32_t) {
    const int d = (int)h_.d;
    const float eps = h_.rms_eps;
    if (L.local) {
        rms_rows({mixed_, L.attn_norm, in_[0], 1, d, eps}, st_);
        in_ptr_[0] = in_ptr_[1] = in_ptr_[2] = in_[0];
        return;
    }
    const float* norms[3] = {L.q_inp_norm, L.k_inp_norm, L.v_inp_norm};
    for (int j = 0; j < 3; j++) {
        rms_rows({mixed_ + (size_t)j * d, norms[j], in_[j], 1, d, eps}, st_);
        in_ptr_[j] = in_[j];
    }
}

// The norms of the inputs in place: SWA layers one norm (one input without messages), global layers one per input
void Forward::norm_inputs(const DevLayer& L, bool messages) {
    const int d = (int)h_.d;
    const float eps = h_.rms_eps;
    const float* norms[3] = {L.q_inp_norm, L.k_inp_norm, L.v_inp_norm};
    for (int j = 0; j < 3; j++) {
        if (L.local && !messages && j > 0) {
            in_ptr_[j] = in_[0];
            continue;
        }
        rms_rows({in_[j], L.local ? L.attn_norm : norms[j], in_[j], T_, d, eps}, st_);
        in_ptr_[j] = in_[j];
    }
}

// Decode without messages: the depth mix and the input norms in one launch, the inputs stay in mixed_
void Forward::mixed_inputs(const DevLayer& L) {
    const int d = (int)h_.d, nq = L.local ? 1 : 3;
    DepthMix mix{blocks_, cur_, L.attn_res_query, mixed_, (int)nb_, nq, d, T_, (int64_t)kRingLimit * d};
    mix.norm_eps = h_.rms_eps;
    if (L.local)
        mix.norm[0] = L.attn_norm;
    else
        mix.norm[0] = L.q_inp_norm, mix.norm[1] = L.k_inp_norm, mix.norm[2] = L.v_inp_norm;
    depth_mix_batched(mix, st_);
    for (int j = 0; j < 3; j++) in_ptr_[j] = mixed_ + (L.local ? 0 : (size_t)j * d);
    prof_->mark("mix_attn");
}

// The inputs of Q, K and V (SWA layers: the same one without messages) in in_[0..2]: depth mix, controller, norms
void Forward::attention_inputs(uint32_t ip, bool messages) {
    const DevLayer& L = w_.layers[ip];
    const int d = (int)h_.d;
    const int nq = L.local ? 1 : 3;
    if (decoding_ && (fuse_ & kFuseMix) && !messages && L.attn_res_query) return mixed_inputs(L);
    if (L.attn_res_query)
        depth_mix({blocks_, cur_, L.attn_res_query, mixed_, (int)nb_, nq, d, T_, (int64_t)kRingLimit * d}, st_);
    prof_->mark("mix_attn");
    if (decoding_ && (fuse_ & kFuseCopies) && !messages && L.attn_res_query) {
        norm_mixed(L, ip);
        prof_->mark("norm_in");
        return;
    }
    for (int j = 0; j < 3; j++) {
        if (L.attn_res_query)
            copy_rows(in_[j], d, mixed_ + (size_t)(L.local ? 0 : j) * d, (int64_t)nq * d, d, T_);
        else
            copy_d2d(in_[j], cur_, (size_t)T_ * d);
        if (messages) control(L.ctrl[j], in_[j], msgs_ + (size_t)j * d);
    }
    norm_inputs(L, messages);
    prof_->mark("norm_in");
}

// All matvecs on the visit's inputs in one launch (decode only); the output gate is part of it. False: not built (a
// format the chain has no loop for), the caller runs them one by one
bool Forward::qkv_chain(const DevLayer& L) {
    const auto key = std::make_pair(&L, messages_);
    auto it = chains_->qkv.find(key);
    if (it == chains_->qkv.end()) {
        auto task = [](const DevMat& m, const float* x, float* y) {
            return MatvecTask{m.type, m.in, m.rows, m.w, x, y};
        };
        std::vector<MatvecTask> t = {task(L.q, in_ptr_[0], q_),       task(L.rel, in_ptr_[0], r_),
                                     task(L.sink, in_ptr_[0], sink_), task(L.k, in_ptr_[1], k_),
                                     task(L.v, in_ptr_[2], v_),       task(L.gate, in_ptr_[0], g_)};
        if (!L.local)
            t.push_back(task(L.k_conv_proj, in_ptr_[1], kd_)), t.push_back(task(L.v_conv_proj, in_ptr_[2], vd_));
        std::unique_ptr<MatvecChain> chain;
        try {
            chain = std::make_unique<MatvecChain>(t, std::vector<int>{0, (int)t.size()});
        } catch (const std::runtime_error&) {
        }
        it = chains_->qkv.emplace(key, std::move(chain)).first;
    }
    if (!it->second) return false;
    it->second->run_grouped(st_);
    return true;
}

// The matvecs of Q, K, V, R, sink and gate from the inputs (decode, graph: K, V and the gate on side branches beside Q,
// R and the sink: each matvec is too small to fill the GPU alone)
void Forward::qkv_matvecs(const DevLayer& L) {
    gate_done_ = decoding_ && (fuse_ & kFuseQkv) && qkv_chain(L);
    if (gate_done_) return;
    const int sk = in_ptr_[1] == in_ptr_[0] ? 0 : 1, sv = in_ptr_[2] == in_ptr_[0] ? 0 : 2;
    if (qa_ && decoding_) {
        qa_quantize(in_ptr_[0], (int)h_.d, 0);
        if (sk) qa_quantize(in_ptr_[1], (int)h_.d, 1);
        if (sv) qa_quantize(in_ptr_[2], (int)h_.d, 2);
    }
    fork_begin(0);
    mmq(L.k, in_ptr_[1], k_, sk), mmq(L.v, in_ptr_[2], v_, sv);
    if (!L.local) mm(L.k_conv_proj, in_ptr_[1], kd_), mm(L.v_conv_proj, in_ptr_[2], vd_);
    fork_end(0);
    if (forking_) fork_begin(1), mmq(L.gate, in_ptr_[0], g_, 0), fork_end(1), gate_done_ = true;
    mmq(L.q, in_ptr_[0], q_, 0), mm(L.rel, in_ptr_[0], r_), mm(L.sink, in_ptr_[0], sink_);
    fork_join(0);
}

// Q, K, V and R from the inputs, the short convolutions of K and V, the clips; K and V into the cache of the slot
void Forward::attention_qkvr(const DevLayer& L, Slot& S, uint32_t slot) {
    const int nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim, kv = nkv * hd;
    const int taps = (int)h_.conv, rel = (int)h_.rel, T = T_;
    qkv_matvecs(L);
    prof_->mark("mv_qkv");
    const bool rows = decoding_ && (fuse_ & kFuseRows);  // fewer launches, the same arithmetic per element
    const ShortConv conv_k{S.hist_k, k_, L.k_conv, L.local ? nullptr : kd_, kc_, kv, taps, hd, T};
    const ShortConv conv_v{S.hist_v, v_, L.v_conv, L.local ? nullptr : vd_, vc_, kv, taps, hd, T};
    if (rows)
        short_conv(conv_k, conv_v, st_);
    else
        short_conv(conv_k, st_), short_conv(conv_v, st_);
    prof_->mark("conv_kv");
    const ClipRows clip_q{q_, L.q_clip, T * nh, hd, h_.qk_clip, nh},
        clip_k{kc_, nullptr, T * nkv, hd, h_.qk_clip, T * nkv};
    const ClipRows clip_r{r_, L.rel_clip, T * nh, rel, h_.rel_clip, nh};
    const RmsRows norm_v{vc_, nullptr, vc_, T * nkv, hd, h_.rms_eps};
    if (rows) {
        qkvr_rows({clip_q, clip_k, clip_r, norm_v}, st_);
    } else {
        clip_rows(clip_q, st_), clip_rows(clip_k, st_), rms_rows(norm_v, st_), clip_rows(clip_r, st_);
    }
    prof_->mark("clip");
    if (!L.local) {
        const TauScale tau_q{q_, nh * hd, T, pos_, h_.log_alpha, (float)h_.log_floor, posp()};
        const TauScale tau_r{r_, nh * rel, T, pos_, h_.log_alpha, (float)h_.log_floor, posp()};
        if (rows)
            tau_scale(tau_q, tau_r, st_);
        else
            tau_scale(tau_q, st_), tau_scale(tau_r, st_);
    }
    prof_->mark("tau");
    note("Qcur", slot, q_, (size_t)nh * hd);
    note("Kcur", slot, kc_, kv);
    note("Vcur", slot, vc_, kv);
    note("Rcur", slot, r_, (size_t)nh * rel);
    const int64_t ring = L.local ? h_.window + kChunk : 0;
    kv_write({S.K, kc_, kv, T, pos_, ring, posp()}, {S.V, vc_, kv, T, pos_, ring, posp()}, st_);
    prof_->mark("kv_write");
}

// Attention with the K and V convolutions, clipped Q, K, R, bias and sink, output gate and output convolution
void Forward::attention(uint32_t slot, uint32_t ip) {
    const DevLayer& L = w_.layers[ip];
    Slot& S = slots_[slot];
    attention_qkvr(L, S, slot);
    const int nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim, T = T_;
    attend_rel({q_, r_, sink_, L.rel_bias, S.K, S.V, o_, nh, nkv, hd, (int)h_.rel, (int)h_.rel_extent, T, pos_,
                L.local ? (int64_t)h_.window : 0, L.local ? (int64_t)h_.window + kChunk : 0, posp()},
               st_);
    prof_->mark("attend");
    if (!gate_done_) mmq(L.gate, in_ptr_[0], g_, 0);
    fork_join(1);
    prof_->mark("mv_gate");
    mul_sigmoid(o_, g_, T * nh * hd, st_);
    prof_->mark("mulsig");
    if (qa_ && decoding_) qa_quantize(o_, nh * hd, 3);
    mmq(L.o, o_, oproj_, 3);
    prof_->mark("mv_o");
    short_conv({S.hist_o, oproj_, L.post_conv, nullptr, attn_, (int)h_.d, (int)h_.conv, 1, T}, st_);
    prof_->mark("conv_o");
    note("attn_out", slot, attn_, h_.d);
}

// One visit: depth mix and attention, the residual rule of the blocks, depth mix and MoE
void Forward::layer(uint32_t slot, uint32_t ip, bool messages) {
    const DevLayer& L = w_.layers[ip];
    const int d = (int)h_.d;
    messages_ = messages;
    attention_inputs(ip, messages);
    attention(slot, ip);
    if (ip % h_.res_block == 0)  // a new residual stream starts: the attention output stands alone
        copy_rows(blocks_ + (size_t)nb_++ * d, (int64_t)kRingLimit * d, cur_, d, d, T_);
    else
        ops::axpy(attn_, cur_, 1.0f, T_ * d, st_);
    prof_->mark("resid1");
    copy_d2d(ffn_inp_, attn_, (size_t)T_ * d);
    note("ffn_inp", slot, ffn_inp_, d);
    const bool fused_norm = decoding_ && (fuse_ & kFuseMix) && !messages;
    DepthMix mix{blocks_, ffn_inp_, L.ffn_res_query, y_, (int)nb_, 1, d, T_, (int64_t)kRingLimit * d};
    if (fused_norm) mix.norm[0] = L.ffn_norm, mix.norm_eps = h_.rms_eps;
    fused_norm ? depth_mix_batched(mix, st_) : depth_mix(mix, st_);
    prof_->mark("mix_ffn");
    if (messages) control(L.ctrl[3], y_, msgs_ + (size_t)3 * d);
    if (!fused_norm) rms_rows({y_, L.ffn_norm, y_, T_, d, h_.rms_eps}, st_);
    prof_->mark("norm_ffn");
    moe(L, slot);
    short_conv({slots_[slot].hist_f, acc_, L.ffn_post_conv, nullptr, f_, d, (int)h_.conv, 1, T_}, st_);
    prof_->mark("conv_f");
    note("ffn_out", slot, f_, d);
    ops::axpy(f_, ffn_inp_, 1.0f, T_ * d, st_);
    copy_d2d(cur_, f_, (size_t)T_ * d);
    prof_->mark("resid2");
    note("l_out", slot, cur_, d);
}

}  // namespace tona::gpu::inkling
