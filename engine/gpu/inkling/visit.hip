// One visit of a layer in gpu::inkling::Forward: depth mix and controllers, attention, the residual rule of the blocks,
// the MoE. Order and arithmetic as ref::Inkling2Oracle::layer.
#include <algorithm>

#include "gpu/forward_util.h"
#include "gpu/gemm.h"
#include "gpu/inkling/forward.h"
#include "gpu/inkling/kernels.h"
#include "gpu/ops.h"

namespace tona::gpu::inkling {

namespace {

constexpr float kCtrlEps = 1e-6f;  // the controller's RMS norms (ref::controller)

void copy_d2d(float* dst, const float* src, size_t n) {
    HIPCHECK(hipMemcpy(dst, src, n * sizeof(float), hipMemcpyDeviceToDevice));
}

}  // namespace

// out = cur - tanh(forget) cur + tanh(gain) msg, gates from down(rmsnorm([cur; msg]))
void Forward::control(const Ctrl& c, const float* cur, const float* msg, float* out) {
    const int d = (int)h_.d;
    copy_d2d(ctl_in_, cur, d);
    copy_d2d(ctl_in_ + d, msg, d);
    rms_rows({ctl_in_, nullptr, ctl_in_, 2, d, kCtrlEps}, nullptr);
    mv(c.down, ctl_in_, ctl_gate_);
    mv(c.gain, ctl_gate_, ctl_gain_);
    mv(c.forget, ctl_gate_, ctl_forget_);
    controller_mix({cur, msg, ctl_gain_, ctl_forget_, out, d}, nullptr);
}

// The inputs of Q, K and V (SWA layers: the same one without messages) in in_[0..2]: depth mix, controller, norms
void Forward::attention_inputs(uint32_t ip, bool messages) {
    const DevLayer& L = w_.layers[ip];
    const int d = (int)h_.d;
    const int nq = L.local ? 1 : 3;
    if (L.attn_res_query) depth_mix({blocks_, cur_, L.attn_res_query, mixed_, (int)nb_, nq, d}, nullptr);
    for (int j = 0; j < 3; j++) {
        const float* src = !L.attn_res_query ? cur_ : mixed_ + (size_t)(L.local ? 0 : j) * d;
        if (messages)
            control(L.ctrl[j], src, msgs_ + (size_t)j * d, in_[j]);
        else
            copy_d2d(in_[j], src, d);
    }
    const float eps = h_.rms_eps;
    if (L.local) {
        for (int j = 0; j < 3; j++) {
            if (!messages && j > 0) {
                in_ptr_[j] = in_[0];
                continue;
            }
            rms_rows({in_[j], L.attn_norm, in_[j], 1, d, eps}, nullptr);
            in_ptr_[j] = in_[j];
        }
        return;
    }
    const float* norms[3] = {L.q_inp_norm, L.k_inp_norm, L.v_inp_norm};
    for (int j = 0; j < 3; j++) {
        rms_rows({in_[j], norms[j], in_[j], 1, d, eps}, nullptr);
        in_ptr_[j] = in_[j];
    }
}

// Q, K, V and R from the inputs, the short convolutions of K and V, the clips; K and V into the cache of the slot
void Forward::attention_qkvr(const DevLayer& L, Slot& S, uint32_t slot) {
    const int nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim, kv = nkv * hd;
    const int taps = (int)h_.conv, rel = (int)h_.rel;
    mv(L.q, in_ptr_[0], q_), mv(L.rel, in_ptr_[0], r_), mv(L.sink, in_ptr_[0], sink_);
    mv(L.k, in_ptr_[1], k_), mv(L.v, in_ptr_[2], v_);
    if (!L.local) mv(L.k_conv_proj, in_ptr_[1], kd_), mv(L.v_conv_proj, in_ptr_[2], vd_);
    short_conv({S.hist_k, k_, L.k_conv, L.local ? nullptr : kd_, kc_, kv, taps, hd}, nullptr);
    short_conv({S.hist_v, v_, L.v_conv, L.local ? nullptr : vd_, vc_, kv, taps, hd}, nullptr);
    clip_rows({q_, L.q_clip, nh, hd, h_.qk_clip}, nullptr);
    clip_rows({kc_, nullptr, nkv, hd, h_.qk_clip}, nullptr);
    rms_rows({vc_, nullptr, vc_, nkv, hd, h_.rms_eps}, nullptr);
    clip_rows({r_, L.rel_clip, nh, rel, h_.rel_clip}, nullptr);
    if (!L.local) scale(q_, tau_, nh * hd, nullptr), scale(r_, tau_, nh * rel, nullptr);
    note("Qcur", slot, q_, (size_t)nh * hd);
    note("Kcur", slot, kc_, kv);
    note("Vcur", slot, vc_, kv);
    note("Rcur", slot, r_, (size_t)nh * rel);
    const int64_t cell = L.local ? pos_ % h_.window : pos_;
    copy_d2d(S.K + cell * kv, kc_, kv);
    copy_d2d(S.V + cell * kv, vc_, kv);
}

// Attention with the K and V convolutions, clipped Q, K, R, bias and sink, output gate and output convolution
void Forward::attention(uint32_t slot, uint32_t ip) {
    const DevLayer& L = w_.layers[ip];
    Slot& S = slots_[slot];
    attention_qkvr(L, S, slot);
    const int nh = (int)h_.n_head, nkv = (int)h_.n_head_kv, hd = (int)h_.head_dim;
    const int64_t first = L.local ? std::max<int64_t>(0, pos_ - (int64_t)h_.window + 1) : 0;
    attend_rel({q_, r_, sink_, L.rel_bias, S.K, S.V, scratch_, o_, nh, nkv, hd, (int)h_.rel, (int)h_.rel_extent, pos_,
                first, L.local ? (int64_t)h_.window : 0},
               nullptr);
    mv(L.gate, in_ptr_[0], g_);
    mul_sigmoid(o_, g_, nh * hd, nullptr);
    mv(L.o, o_, oproj_);
    short_conv({S.hist_o, oproj_, L.post_conv, nullptr, attn_, (int)h_.d, (int)h_.conv, 1}, nullptr);
    note("attn_out", slot, attn_, h_.d);
}

// The routed experts of one visit: router, top-k on the device, the picked experts through matvec or GEMM
void Forward::moe(const DevLayer& L, uint32_t slot) {
    const int d = (int)h_.d, ff = (int)h_.expert_ff, n = (int)h_.n_used;
    mv(L.router, y_, router_);
    route({router_, L.router_bias, idx_dev_, w_dev_, (int)h_.n_expert, n, 1e-20f, h_.expert_scale}, nullptr);
    std::vector<int32_t> idx(n);
    std::vector<float> wt(n);
    HIPCHECK(hipMemcpy(idx.data(), idx_dev_, n * sizeof(int32_t), hipMemcpyDeviceToHost));
    HIPCHECK(hipMemcpy(wt.data(), w_dev_, n * sizeof(float), hipMemcpyDeviceToHost));
    HIPCHECK(hipMemset(acc_, 0, d * sizeof(float)));
    for (int i = 0; i < n; i++) {
        mv(L.gate_up.expert(idx[i]), y_, gu_);
        situ(gu_, act_, ff, h_.situ_gate, h_.situ_up, nullptr);
        mv(L.down.expert(idx[i]), act_, eout_);
        ops::axpy(acc_, eout_, wt[i], d);
    }
    if (tap_) tap_("experts", slot, std::vector<float>(idx.begin(), idx.end()));
}

// One visit: depth mix and attention, the residual rule of the blocks, depth mix and MoE
void Forward::layer(uint32_t slot, uint32_t ip, bool messages) {
    const DevLayer& L = w_.layers[ip];
    const int d = (int)h_.d;
    attention_inputs(ip, messages);
    attention(slot, ip);
    if (ip % h_.res_block == 0)
        copy_d2d(blocks_ + (size_t)nb_++ * d, cur_,
                 d);  // a new residual stream starts: the attention output stands alone
    else
        ops::axpy(attn_, cur_, 1.0f, d);
    copy_d2d(ffn_inp_, attn_, d);
    note("ffn_inp", slot, ffn_inp_, d);
    depth_mix({blocks_, ffn_inp_, L.ffn_res_query, y_, (int)nb_, 1, d}, nullptr);
    if (messages) {
        control(L.ctrl[3], y_, msgs_ + (size_t)3 * d, tmp_);
        copy_d2d(y_, tmp_, d);
    }
    rms_rows({y_, L.ffn_norm, y_, 1, d, h_.rms_eps}, nullptr);
    moe(L, slot);
    short_conv({slots_[slot].hist_f, acc_, L.ffn_post_conv, nullptr, f_, d, (int)h_.conv, 1}, nullptr);
    note("ffn_out", slot, f_, d);
    ops::axpy(f_, ffn_inp_, 1.0f, d);
    copy_d2d(cur_, f_, d);
    note("l_out", slot, cur_, d);
}

}  // namespace tona::gpu::inkling
