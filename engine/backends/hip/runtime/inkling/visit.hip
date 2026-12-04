// One visit of a layer in gpu::inkling::Forward for the T_ tokens of a call: depth mix and controllers, attention, the
// residual rule of the blocks, the MoE. Order and arithmetic as ref::Inkling2Oracle::layer.
#include <algorithm>
#include <stdexcept>
#include <vector>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/kernels/ops.h"
#include "backends/hip/runtime/inkling/forward.h"
#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/prof.h"

namespace tona::gpu::inkling {

namespace {

constexpr float kCtrlEps = 1e-6f;  // the controller's RMS norms (ref::controller)
constexpr int kRingLimit = 12;     // as forward.hip: block states per token

bool is_f32_or_bf16(uint32_t t) { return t == 0 || t == 30; }

bool can_batch_small_mv(const DevLayer& L) {
    if (!is_f32_or_bf16(L.rel.type) || !is_f32_or_bf16(L.sink.type)) return false;
    return L.local || (is_f32_or_bf16(L.k_conv_proj.type) && is_f32_or_bf16(L.v_conv_proj.type));
}

bool can_batch_ctrls(const DevLayer& L, int rank) {
    return L.attn_res_query && ctl_fused_supported(rank) && L.ctrl[0].down.type == 30 && L.ctrl[1].down.type == 30 &&
           L.ctrl[2].down.type == 30;
}

bool can_fast_ctrl(const Ctrl& c, int rank) {
    return ctl_fused_supported(rank) && c.down.type == 30 && c.gain.type == 30 && c.forget.type == 30;
}

bool can_multi_qkv(const DevLayer& L) {
    return matvec_q8_supported(L.k.type) && matvec_q8_supported(L.v.type) && matvec_q8_supported(L.q.type) &&
           matvec_q8_supported(L.gate.type);
}

bool use_mixed_inputs(bool decoding, bool verifying, bool turbo, bool qa, bool fuse_mix, const DevLayer& L) {
    if (decoding) return fuse_mix;
    return L.local || (verifying && turbo && qa && can_batch_small_mv(L));
}

bool use_norm_mixed(bool decoding, bool messages, bool fuse_copies, const DevLayer& L) {
    return decoding && fuse_copies && !messages && L.attn_res_query != nullptr;
}

}  // namespace

// cur <- cur - tanh(forget) cur + tanh(gain) msg, gates from down(rmsnorm([cur; msg])); msg of token t at t * 4 d
void Forward::control(const Ctrl& c, float* cur, const float* msg) {
    const int d = (int)h_.d;
    if ((decoding_ || verifying_) && (fuse_ & kFuseCtl2) && c.down.type == 30 && c.gain.type == 30 &&
        c.forget.type == 30 && ctl_fused_supported((int)h_.gate_rank)) {  // five launches become two
        ctl_fused({cur, ctl_gate_, msg, (const uint16_t*)c.down.w, (const uint16_t*)c.gain.w,
                   (const uint16_t*)c.forget.w, d, (int)h_.gate_rank, kCtrlEps, T_, 4 * d},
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
    ctl_norm_rows({cur, msg, 4 * d, ctl_in_, d, T_, kCtrlEps}, st_);
    prof_->mark("c_norm");
    mm(c.down, ctl_in_, ctl_gate_);
    prof_->mark("c_down");
    mm(c.gain, ctl_gate_, ctl_gain_);
    mm(c.forget, ctl_gate_, ctl_forget_);
    prof_->mark("c_gain_forget");
    controller_mix({cur, msg, ctl_gain_, ctl_forget_, cur, d, T_, 4 * d}, st_);
    prof_->mark("c_mix");
}

// Without messages the inputs are the depth mix's rows, normed straight into in_ (no copy of the mix first)
void Forward::norm_mixed(const DevLayer& L, uint32_t) {
    const int d = (int)h_.d;
    const float eps = h_.rms_eps;
    in_stride_ = d;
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
    in_stride_ = d;
}

// Decode/verify without messages: the depth mix, input norms, and Q8 quantization in one launch
void Forward::mixed_inputs(const DevLayer& L) {
    const int d = (int)h_.d, nq = L.local ? 1 : 3;
    DepthMix mix{blocks_, cur_, L.attn_res_query, mixed_, (int)nb_, nq, d, T_, (int64_t)kRingLimit * d};
    mix.norm_eps = h_.rms_eps;
    if (L.local)
        mix.norm[0] = L.attn_norm;
    else
        mix.norm[0] = L.q_inp_norm, mix.norm[1] = L.k_inp_norm, mix.norm[2] = L.v_inp_norm;
    if (qa_ && (decoding_ || verifying_) && (fuse_ & kFuseTurbo)) {
        for (int j = 0; j < nq; j++) mix.q8_q[j] = qa_q_[j], mix.q8_m[j] = qa_m_[j];
        qa_done_ = true;
    }
    depth_mix_batched(mix, st_);
    for (int j = 0; j < 3; j++) in_ptr_[j] = mixed_ + (L.local ? 0 : (size_t)j * d);
    in_stride_ = (int64_t)nq * d;
    prof_->mark("mix_attn");
}

// Decode/verify with messages: depth mix, 3 batched controllers (2 launches), and 3 batched norms + Q8 (1 launch)
void Forward::attention_inputs_msg_fast(const DevLayer& L) {
    const int d = (int)h_.d, nq = L.local ? 1 : 3;
    DepthMix amix{blocks_, cur_, L.attn_res_query, mixed_, (int)nb_, nq, d, T_, (int64_t)kRingLimit * d};
    amix.inv_rms = inv_rms_ + 32;
    depth_mix_batched(amix, st_);
    prof_->mark("mix_attn");
    CtlBatch cb{};
    cb.gate = ctl_gate_, cb.n_ctl = 3, cb.d = d, cb.rank = (int)h_.gate_rank, cb.eps = kCtrlEps;
    cb.tokens = T_, cb.cur_stride = (int64_t)nq * d, cb.msg_stride = (int64_t)4 * d;
    cb.inv_cur_stride = nq, cb.inv_msg_stride = 4;
    for (int j = 0; j < 3; j++) {
        cb.cur[j] = mixed_ + (L.local ? 0 : (size_t)j * d), cb.msg[j] = msgs_ + (size_t)j * d, cb.out[j] = in_[j];
        cb.down[j] = (const uint16_t*)L.ctrl[j].down.w, cb.gain[j] = (const uint16_t*)L.ctrl[j].gain.w;
        cb.forget[j] = (const uint16_t*)L.ctrl[j].forget.w;
        cb.inv_cur[j] = inv_rms_ + 32 + (L.local ? 0 : j), cb.inv_msg[j] = inv_rms_ + j;
    }
    ctl_fused_batch(cb, st_);
    prof_->mark("c_fused");
    RmsQ8Batch rb{};
    rb.n_rows = 3, rb.d = d, rb.eps = h_.rms_eps, rb.tokens = T_;
    const float* norms[3] = {L.q_inp_norm, L.k_inp_norm, L.v_inp_norm};
    for (int j = 0; j < 3; j++) {
        rb.x[j] = in_[j], rb.w[j] = L.local ? L.attn_norm : norms[j];
        rb.q8_q[j] = qa_ ? qa_q_[j] : nullptr, rb.q8_m[j] = qa_ ? qa_m_[j] : nullptr;
        in_ptr_[j] = in_[j];
    }
    in_stride_ = d;
    rms_q8_batch(rb, st_);
    qa_done_ = qa_;
    prof_->mark("norm_in");
}

void Forward::attention_inputs_slow(const DevLayer& L, int nq, bool messages) {
    const int d = (int)h_.d;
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

// The inputs of Q, K and V (SWA layers: the same one without messages) in in_[0..2]: depth mix, controller, norms
void Forward::attention_inputs(uint32_t ip, bool messages) {
    const DevLayer& L = w_.layers[ip];
    const int d = (int)h_.d, nq = L.local ? 1 : 3;
    qa_done_ = false;
    const bool turbo = (decoding_ || verifying_) && (fuse_ & kFuseTurbo) && !tap_;
    if (!messages && L.attn_res_query &&
        use_mixed_inputs(decoding_, verifying_, turbo, qa_, (fuse_ & kFuseMix) != 0, L))
        return mixed_inputs(L);
    if (turbo && messages && can_batch_ctrls(L, (int)h_.gate_rank)) return attention_inputs_msg_fast(L);
    if (L.attn_res_query)
        depth_mix({blocks_, cur_, L.attn_res_query, mixed_, (int)nb_, nq, d, T_, (int64_t)kRingLimit * d}, st_);
    prof_->mark("mix_attn");
    if (use_norm_mixed(decoding_, messages, (fuse_ & kFuseCopies) != 0, L)) {
        norm_mixed(L, ip);
        prof_->mark("norm_in");
        return;
    }
    attention_inputs_slow(L, nq, messages);
}

bool Forward::try_small_mv_batch(const DevLayer& L) {
    if (!(decoding_ || verifying_) || !(fuse_ & kFuseTurbo) || !can_batch_small_mv(L)) return false;
    SmallMvBatch sb{};
    sb.in = (int)h_.d, sb.tokens = T_;
    sb.w[0] = L.rel.w, sb.type[0] = L.rel.type, sb.x[0] = in_ptr_[0], sb.y[0] = r_, sb.rows[0] = (int)L.rel.rows;
    sb.w[1] = L.sink.w, sb.type[1] = L.sink.type, sb.x[1] = in_ptr_[0], sb.y[1] = sink_, sb.rows[1] = (int)L.sink.rows;
    sb.x_stride[0] = sb.x_stride[1] = in_stride_;
    sb.n_mats = 2;
    if (!L.local) {
        sb.w[2] = L.k_conv_proj.w, sb.type[2] = L.k_conv_proj.type, sb.x[2] = in_ptr_[1], sb.y[2] = kd_,
        sb.rows[2] = (int)L.k_conv_proj.rows;
        sb.w[3] = L.v_conv_proj.w, sb.type[3] = L.v_conv_proj.type, sb.x[3] = in_ptr_[2], sb.y[3] = vd_,
        sb.rows[3] = (int)L.v_conv_proj.rows;
        sb.x_stride[2] = sb.x_stride[3] = in_stride_;
        sb.n_mats = 4;
    }
    small_mv_batch(sb, st_);
    return true;
}

// The matvecs of Q, K, V, R, sink and gate from the inputs (decode/verify: group same-type Q/K/V/Gate into one launch)
void Forward::qkv_matvecs(const DevLayer& L) {
    const int sk = in_ptr_[1] == in_ptr_[0] ? 0 : 1, sv = in_ptr_[2] == in_ptr_[0] ? 0 : 2;
    gate_done_ = false;
    if (qa_ && (decoding_ || verifying_) && !qa_done_) {
        qa_quantize(in_ptr_[0], T_ * (int)h_.d, 0);
        if (sk) qa_quantize(in_ptr_[1], T_ * (int)h_.d, 1);
        if (sv) qa_quantize(in_ptr_[2], T_ * (int)h_.d, 2);
    }
    if (qa_ && turbo_on() && can_multi_qkv(L)) {
        matvec_q8_multi({L.q.in,
                         4,
                         T_,
                         {L.k.type, L.v.type, L.q.type, L.gate.type},
                         {L.k.w, L.v.w, L.q.w, L.gate.w},
                         {L.k.rows, L.v.rows, L.q.rows, L.gate.rows},
                         {qa_q_[sk], qa_q_[sv], qa_q_[0], qa_q_[0]},
                         {qa_m_[sk], qa_m_[sv], qa_m_[0], qa_m_[0]},
                         {k_, v_, q_, g_}},
                        st_);
        gate_done_ = true;
    } else {
        mmq(L.k, in_ptr_[1], k_, sk), mmq(L.v, in_ptr_[2], v_, sv), mmq(L.q, in_ptr_[0], q_, 0);
    }
    if (try_small_mv_batch(L)) return;
    if (!L.local) mm(L.k_conv_proj, in_ptr_[1], kd_), mm(L.v_conv_proj, in_ptr_[2], vd_);
    mm(L.rel, in_ptr_[0], r_), mm(L.sink, in_ptr_[0], sink_);
}

void Forward::attention_qkvr_fused(const DevLayer& L, Slot& S) {
    const int64_t ring = L.local ? h_.window + kChunk : 0;
    qkvr_fused({q_,
                r_,
                S.hist_k,
                S.hist_v,
                S.K,
                S.V,
                k_,
                v_,
                L.k_conv,
                L.v_conv,
                L.local ? nullptr : kd_,
                L.local ? nullptr : vd_,
                L.q_clip,
                L.rel_clip,
                posp(),
                pos_,
                ring,
                (int)h_.n_head,
                (int)h_.n_head_kv,
                (int)h_.head_dim,
                (int)h_.rel,
                (int)h_.conv,
                h_.qk_clip,
                h_.rel_clip,
                h_.rms_eps,
                h_.log_alpha,
                (float)h_.log_floor,
                L.local,
                T_,
                hist_step_ptr(S.hist_k),
                hist_step_ptr(S.hist_v),
                (int64_t)hist_floats_},
               st_);
    prof_->mark("conv_kv");
}

// Q, K, V and R from the inputs, the short convolutions of K and V, the clips; K and V into the cache of the slot
void Forward::attention_qkvr(const DevLayer& L, Slot& S, uint32_t slot) {
    const int nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim, kv = nkv * hd;
    const int taps = (int)h_.conv, rel = (int)h_.rel, T = T_;
    qkv_matvecs(L);
    prof_->mark("mv_qkv");
    const int64_t ring = L.local ? h_.window + kChunk : 0;
    if ((decoding_ || verifying_) && (fuse_ & kFuseTurbo) && !tap_ && hd == 128) return attention_qkvr_fused(L, S);
    const bool rows = decoding_ && (fuse_ & kFuseRows);  // fewer launches, the same arithmetic per element
    const ShortConv conv_k{S.hist_k,
                           k_,
                           L.k_conv,
                           L.local ? nullptr : kd_,
                           kc_,
                           kv,
                           taps,
                           hd,
                           T,
                           hist_step_ptr(S.hist_k),
                           (int64_t)hist_floats_};
    const ShortConv conv_v{S.hist_v,
                           v_,
                           L.v_conv,
                           L.local ? nullptr : vd_,
                           vc_,
                           kv,
                           taps,
                           hd,
                           T,
                           hist_step_ptr(S.hist_v),
                           (int64_t)hist_floats_};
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
    kv_write({S.K, kc_, kv, T, pos_, ring, posp()}, {S.V, vc_, kv, T, pos_, ring, posp()}, st_);
    prof_->mark("kv_write");
}

void Forward::attention_mulsig(const DevLayer& L, int n, bool turbo, bool fuse_mulsig) {
    if (!gate_done_) {
        mmq(L.gate, in_ptr_[0], g_, 0);
        prof_->mark("mv_gate");
    }
    if (fuse_mulsig) return;
    if (turbo) {
        mulsig_q8(o_, g_, n, qa_ ? qa_q_[3] : nullptr, qa_ ? qa_m_[3] : nullptr, st_);
    } else {
        mul_sigmoid(o_, g_, n, st_);
        if (qa_ && (decoding_ || verifying_)) qa_quantize(o_, n, 3);
    }
    prof_->mark("mulsig");
}

// Attention with the K and V convolutions, clipped Q, K, R, bias and sink, output gate and output convolution
void Forward::attention(uint32_t slot, uint32_t ip) {
    const DevLayer& L = w_.layers[ip];
    Slot& S = slots_[slot];
    attention_qkvr(L, S, slot);
    const int nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim, T = T_;
    const bool turbo = turbo_on();
    const int64_t win = L.local ? (int64_t)h_.window : 0, ring = L.local ? (int64_t)h_.window + kChunk : 0;
    AttendRel ar{q_, r_,   sink_, L.rel_bias, S.K,    S.V,          o_, nh, nkv, hd, (int)h_.rel, (int)h_.rel_extent,
                 T,  pos_, win,   ring,       posp(), attn_scratch_};
    const bool fuse_mulsig = turbo && gate_done_ && attend_gqa_supported(ar);
    if (fuse_mulsig) ar.gate = g_, ar.q8_q = qa_ ? qa_q_[3] : nullptr, ar.q8_m = qa_ ? qa_m_[3] : nullptr;
    attend_rel(ar, st_);
    prof_->mark("attend");
    attention_mulsig(L, T * nh * hd, turbo, fuse_mulsig);
    mmq(L.o, o_, oproj_, 3);
    prof_->mark("mv_o");
    if (turbo) return;
    short_conv({S.hist_o, oproj_, L.post_conv, nullptr, attn_, (int)h_.d, (int)h_.conv, 1, T, hist_step_ptr(S.hist_o),
                (int64_t)hist_floats_},
               st_);
    prof_->mark("conv_o");
    note("attn_out", slot, attn_, h_.d);
}

void Forward::layer_ffn_prep(const DevLayer& L, bool messages, bool turbo) {
    const int d = (int)h_.d;
    ffn_q8_done_ = false;
    const bool fused_norm = (!decoding_ || (fuse_ & kFuseMix) != 0) && !messages;
    const bool fast_msg = messages && turbo && (fuse_ & kFuseCtl2) && can_fast_ctrl(L.ctrl[3], (int)h_.gate_rank);
    DepthMix mix{blocks_, ffn_inp_, L.ffn_res_query, y_, (int)nb_, 1, d, T_, (int64_t)kRingLimit * d};
    if (fused_norm) {
        mix.norm[0] = L.ffn_norm, mix.norm_eps = h_.rms_eps;
        if (turbo) mix.q8_q[0] = xq_, mix.q8_m[0] = xm_, ffn_q8_done_ = true;
    } else if (fast_msg) {
        mix.inv_rms = inv_rms_ + 56;
    }
    (fused_norm || fast_msg) ? depth_mix_batched(mix, st_) : depth_mix(mix, st_);
    prof_->mark("mix_ffn");
    if (fast_msg) {
        const Ctrl& c = L.ctrl[3];
        ctl_fused(
            {y_, ctl_gate_, msgs_ + (size_t)3 * d, (const uint16_t*)c.down.w, (const uint16_t*)c.gain.w,
             (const uint16_t*)c.forget.w, d, (int)h_.gate_rank, kCtrlEps, T_, 4 * d, inv_rms_ + 56, inv_rms_ + 3, 1, 4},
            st_);
        prof_->mark("c_fused");
    } else if (messages) {
        control(L.ctrl[3], y_, msgs_ + (size_t)3 * d);
    }
    if (fused_norm) {
        prof_->mark("norm_ffn");
        return;
    }
    if (turbo) {
        rms_q8_batch({{y_, nullptr, nullptr},
                      {L.ffn_norm, nullptr, nullptr},
                      {xq_, nullptr, nullptr},
                      {xm_, nullptr, nullptr},
                      1,
                      d,
                      h_.rms_eps,
                      T_},
                     st_);
        ffn_q8_done_ = true;
    } else {
        rms_rows({y_, L.ffn_norm, y_, T_, d, h_.rms_eps}, st_);
    }
    prof_->mark("norm_ffn");
}

// One visit: depth mix and attention, the residual rule of the blocks, depth mix and MoE
void Forward::layer(uint32_t slot, uint32_t ip, bool messages) {
    const DevLayer& L = w_.layers[ip];
    const int d = (int)h_.d;
    const bool turbo = (decoding_ || verifying_) && (fuse_ & kFuseTurbo) && !tap_;
    if (dspark_) capture_feat(visit_idx_, cur_);
    visit_idx_++;
    messages_ = messages;
    attention_inputs(ip, messages);
    attention(slot, ip);
    if (turbo) {
        const bool push = ip % h_.res_block == 0;
        conv_resid1({slots_[slot].hist_o, blocks_, ffn_inp_, oproj_, L.post_conv, cur_, d, (int)h_.conv, (int)nb_, push,
                     T_, (int64_t)kRingLimit * d, hist_step_ptr(slots_[slot].hist_o), (int64_t)hist_floats_},
                    st_);
        if (push) nb_++;
        prof_->mark("resid1");
    } else {
        if (ip % h_.res_block == 0)
            copy_rows(blocks_ + (size_t)nb_++ * d, (int64_t)kRingLimit * d, cur_, d, d, T_);
        else
            ops::axpy(attn_, cur_, 1.0f, T_ * d, st_);
        prof_->mark("resid1");
        copy_d2d(ffn_inp_, attn_, (size_t)T_ * d);
        note("ffn_inp", slot, ffn_inp_, d);
    }
    if (skip_last_moe_) return layer_ffn_tail(slot, L);
    layer_ffn_prep(L, messages, turbo);
    moe(L, slot);
    if (turbo) {
        combine_conv_resid2({slots_[slot].hist_f, cur_, eout_, w_dev_, L.ffn_post_conv, ffn_inp_, (int)h_.n_used, d,
                             (int)h_.conv, T_, hist_step_ptr(slots_[slot].hist_f), (int64_t)hist_floats_},
                            st_);
        prof_->mark("resid2");
        return;
    }
    short_conv({slots_[slot].hist_f, acc_, L.ffn_post_conv, nullptr, f_, d, (int)h_.conv, 1, T_,
                hist_step_ptr(slots_[slot].hist_f), (int64_t)hist_floats_},
               st_);
    prof_->mark("conv_f");
    note("ffn_out", slot, f_, d);
    ops::axpy(f_, ffn_inp_, 1.0f, T_ * d, st_);
    copy_d2d(cur_, f_, (size_t)T_ * d);
    prof_->mark("resid2");
    note("l_out", slot, cur_, d);
}

}  // namespace tona::gpu::inkling
