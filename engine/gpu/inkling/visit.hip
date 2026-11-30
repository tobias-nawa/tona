// One visit of a layer in gpu::inkling::Forward for the T_ tokens of a call: depth mix and controllers, attention, the
// residual rule of the blocks, the MoE. Order and arithmetic as ref::Inkling2Oracle::layer.
#include <algorithm>

#include "gpu/forward_util.h"
#include "gpu/inkling/forward.h"
#include "gpu/inkling/kernels.h"
#include "gpu/ops.h"

namespace tona::gpu::inkling {

namespace {

constexpr float kCtrlEps = 1e-6f;  // the controller's RMS norms (ref::controller)
constexpr int kRingLimit = 12;     // as forward.hip: block states per token

void copy_d2d(float* dst, const float* src, size_t n) {
    HIPCHECK(hipMemcpy(dst, src, n * sizeof(float), hipMemcpyDeviceToDevice));
}

}  // namespace

// cur <- cur - tanh(forget) cur + tanh(gain) msg, gates from down(rmsnorm([cur; msg])); msg of token t at t * 4 d
void Forward::control(const Ctrl& c, float* cur, const float* msg) {
    const int d = (int)h_.d;
    concat_rows({cur, msg, 4 * d, ctl_in_, d, T_}, nullptr);
    rms_rows({ctl_in_, nullptr, ctl_in_, 2 * T_, d, kCtrlEps}, nullptr);
    mm(c.down, ctl_in_, ctl_gate_);
    mm(c.gain, ctl_gate_, ctl_gain_);
    mm(c.forget, ctl_gate_, ctl_forget_);
    controller_mix({cur, msg, ctl_gain_, ctl_forget_, ctl_out_, d, T_, 4 * d}, nullptr);
    copy_d2d(cur, ctl_out_, (size_t)T_ * d);
}

// The inputs of Q, K and V (SWA layers: the same one without messages) in in_[0..2]: depth mix, controller, norms
void Forward::attention_inputs(uint32_t ip, bool messages) {
    const DevLayer& L = w_.layers[ip];
    const int d = (int)h_.d;
    const int nq = L.local ? 1 : 3;
    if (L.attn_res_query)
        depth_mix({blocks_, cur_, L.attn_res_query, mixed_, (int)nb_, nq, d, T_, (int64_t)kRingLimit * d}, nullptr);
    for (int j = 0; j < 3; j++) {
        if (L.attn_res_query)
            copy_rows(in_[j], d, mixed_ + (size_t)(L.local ? 0 : j) * d, (int64_t)nq * d, d, T_);
        else
            copy_d2d(in_[j], cur_, (size_t)T_ * d);
        if (messages) control(L.ctrl[j], in_[j], msgs_ + (size_t)j * d);
    }
    const float eps = h_.rms_eps;
    if (L.local) {
        for (int j = 0; j < 3; j++) {
            if (!messages && j > 0) {
                in_ptr_[j] = in_[0];
                continue;
            }
            rms_rows({in_[j], L.attn_norm, in_[j], T_, d, eps}, nullptr);
            in_ptr_[j] = in_[j];
        }
        return;
    }
    const float* norms[3] = {L.q_inp_norm, L.k_inp_norm, L.v_inp_norm};
    for (int j = 0; j < 3; j++) {
        rms_rows({in_[j], norms[j], in_[j], T_, d, eps}, nullptr);
        in_ptr_[j] = in_[j];
    }
}

// Q, K, V and R from the inputs, the short convolutions of K and V, the clips; K and V into the cache of the slot
void Forward::attention_qkvr(const DevLayer& L, Slot& S, uint32_t slot) {
    const int nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim, kv = nkv * hd;
    const int taps = (int)h_.conv, rel = (int)h_.rel, T = T_;
    mm(L.q, in_ptr_[0], q_), mm(L.rel, in_ptr_[0], r_), mm(L.sink, in_ptr_[0], sink_);
    mm(L.k, in_ptr_[1], k_), mm(L.v, in_ptr_[2], v_);
    if (!L.local) mm(L.k_conv_proj, in_ptr_[1], kd_), mm(L.v_conv_proj, in_ptr_[2], vd_);
    short_conv({S.hist_k, k_, L.k_conv, L.local ? nullptr : kd_, kc_, kv, taps, hd, T}, nullptr);
    short_conv({S.hist_v, v_, L.v_conv, L.local ? nullptr : vd_, vc_, kv, taps, hd, T}, nullptr);
    clip_rows({q_, L.q_clip, T * nh, hd, h_.qk_clip, nh}, nullptr);
    clip_rows({kc_, nullptr, T * nkv, hd, h_.qk_clip, T * nkv}, nullptr);
    rms_rows({vc_, nullptr, vc_, T * nkv, hd, h_.rms_eps}, nullptr);
    clip_rows({r_, L.rel_clip, T * nh, rel, h_.rel_clip, nh}, nullptr);
    if (!L.local) {
        tau_scale({q_, nh * hd, T, pos_, h_.log_alpha, (float)h_.log_floor}, nullptr);
        tau_scale({r_, nh * rel, T, pos_, h_.log_alpha, (float)h_.log_floor}, nullptr);
    }
    note("Qcur", slot, q_, (size_t)nh * hd);
    note("Kcur", slot, kc_, kv);
    note("Vcur", slot, vc_, kv);
    note("Rcur", slot, r_, (size_t)nh * rel);
    const int64_t ring = L.local ? h_.window + kChunk : 0;
    kv_write({S.K, kc_, kv, T, pos_, ring}, nullptr);
    kv_write({S.V, vc_, kv, T, pos_, ring}, nullptr);
}

// Attention with the K and V convolutions, clipped Q, K, R, bias and sink, output gate and output convolution
void Forward::attention(uint32_t slot, uint32_t ip) {
    const DevLayer& L = w_.layers[ip];
    Slot& S = slots_[slot];
    attention_qkvr(L, S, slot);
    prof_.mark("qkvr");
    const int nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim, T = T_;
    attend_rel({q_, r_, sink_, L.rel_bias, S.K, S.V, o_, nh, nkv, hd, (int)h_.rel, (int)h_.rel_extent, T, pos_,
                L.local ? (int64_t)h_.window : 0, L.local ? (int64_t)h_.window + kChunk : 0},
               nullptr);
    prof_.mark("attend");
    mm(L.gate, in_ptr_[0], g_);
    mul_sigmoid(o_, g_, T * nh * hd, nullptr);
    mm(L.o, o_, oproj_);
    short_conv({S.hist_o, oproj_, L.post_conv, nullptr, attn_, (int)h_.d, (int)h_.conv, 1, T}, nullptr);
    note("attn_out", slot, attn_, h_.d);
    prof_.mark("o_conv");
}

// One visit: depth mix and attention, the residual rule of the blocks, depth mix and MoE
void Forward::layer(uint32_t slot, uint32_t ip, bool messages) {
    const DevLayer& L = w_.layers[ip];
    const int d = (int)h_.d;
    attention_inputs(ip, messages);
    prof_.mark("inputs");
    attention(slot, ip);
    if (ip % h_.res_block == 0)  // a new residual stream starts: the attention output stands alone
        copy_rows(blocks_ + (size_t)nb_++ * d, (int64_t)kRingLimit * d, cur_, d, d, T_);
    else
        ops::axpy(attn_, cur_, 1.0f, T_ * d);
    prof_.mark("attn_resid");
    copy_d2d(ffn_inp_, attn_, (size_t)T_ * d);
    note("ffn_inp", slot, ffn_inp_, d);
    depth_mix({blocks_, ffn_inp_, L.ffn_res_query, y_, (int)nb_, 1, d, T_, (int64_t)kRingLimit * d}, nullptr);
    if (messages) control(L.ctrl[3], y_, msgs_ + (size_t)3 * d);
    rms_rows({y_, L.ffn_norm, y_, T_, d, h_.rms_eps}, nullptr);
    prof_.mark("ffn_mix");
    moe(L, slot);
    prof_.mark("moe");
    short_conv({slots_[slot].hist_f, acc_, L.ffn_post_conv, nullptr, f_, d, (int)h_.conv, 1, T_}, nullptr);
    note("ffn_out", slot, f_, d);
    ops::axpy(f_, ffn_inp_, 1.0f, T_ * d);
    copy_d2d(cur_, f_, (size_t)T_ * d);
    note("l_out", slot, cur_, d);
    prof_.mark("ffn_conv");
}

}  // namespace tona::gpu::inkling
