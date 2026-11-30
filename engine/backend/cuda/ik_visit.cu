// One visit of the Inkling forward (IkForward::Impl): the inputs of the attention (depth mix, controllers, norms), the
// attention with its convolutions, clips, bias and sink, the residual rule of the blocks, the MoE and its convolution.
#include <cmath>

#include "backend/cuda/ik_impl.h"

namespace tona::cuda {

void IkForward::Impl::begin_visit(const Inkling2Visit& v) {
    const size_t d = h.d;
    float* cur = sc("cur", d);
    if (v.in_core && !v.messages && v.layer == h.loop_start) {  // the first core visit: keep the prelude
        copy(sc("prelude", d), cur, d);
        prelude_blocks = n_blocks;
    }
    if (v.starts_pass) {  // the stream restarts from the prelude; the blocks of the last pass and its output are the
                          // bank
        n_bank = 0;
        for (int i = prelude_blocks + 1; i < n_blocks; ++i) {
            DevBuf& b = bank[(size_t)n_bank++];
            if (!b.bytes()) b.alloc(d * 4);
            copy(b.as<float>(), blocks[(size_t)i].as<float>(), d);
        }
        copy(sc("bank_out", d), cur, d);
        copy(cur, sc("prelude", d), d);
        n_blocks = prelude_blocks;
    }
    if (!v.messages) return;
    std::vector<const float*> bp;
    for (int i = 0; i < n_bank; ++i) bp.push_back(bank[(size_t)i].as<float>());
    mix(bp, sc("bank_out", d), w32(*m.layers()[v.layer].loop.msg_query), 4, sc("msg", 4 * d));
}

// The inputs of Q, K and V: depth mix, controllers in the later passes, input norms
void IkForward::Impl::attention_inputs(const Inkling2Visit& v, float* in[3]) {
    const Inkling2Layer& L = m.layers()[v.layer];
    const size_t d = h.d;
    float* cur = sc("cur", d);
    const float* src[3] = {cur, cur, cur};
    float* mixed = sc("mixed", 3 * d);
    if (L.attn_res_query) {
        mix(block_ptrs(), cur, w32(*L.attn_res_query), L.local ? 1 : 3, mixed);
        for (int j = 0; j < 3; ++j) src[j] = mixed + (L.local ? 0 : (size_t)j) * d;
    }
    for (int j = 0; j < 3; ++j) copy(in[j], src[j], d);
    if (v.messages)
        for (int j = 0; j < 3; ++j) control(L.loop, j, in[j], sc("msg", 4 * d) + (size_t)j * d);
    const TensorInfo* norms[3] = {L.q_inp_norm, L.k_inp_norm, L.v_inp_norm};
    for (int j = 0; j < 3; ++j) {
        if (L.local && !v.messages && j > 0)
            copy(in[j], in[0], d);
        else
            rms(in[j], L.local ? L.attn_norm : norms[j]);
    }
}

// Q, K, V, R, sink and the output gate from the inputs; K and V through their convolutions; the clips; the KV cache
void IkForward::Impl::attention_core(const Inkling2Visit& v, float* in[3]) {
    const Inkling2Layer& L = m.layers()[v.layer];
    IkSlot& S = slots[v.slot];
    const int nh = (int)h.n_head, nkv = (int)h.n_head_kv, hd = (int)h.head_dim, rel = (int)h.rel, kvn = nkv * hd;
    for (int j = 0; j < 3; ++j) quantize(qx_in[j], in[j], (int)h.d, 1);
    float *q = sc("q", (size_t)nh * hd), *r = sc("r", (size_t)nh * rel), *kp = sc("kp", kvn), *vp = sc("vp", kvn);
    float *kk = sc("kk", kvn), *vv = sc("vv", kvn), *kd = sc("kd", 32), *vd = sc("vd", 32);
    mv(*L.q, qx_in[0], in[0], q);
    mv(*L.rel, qx_in[0], in[0], r);
    mv(*L.sink, qx_in[0], in[0], sc("sink", nh));
    mv(*L.gate, qx_in[0], in[0], sc("g", (size_t)nh * hd));
    mv(*L.k, qx_in[1], in[1], kp);
    mv(*L.v, qx_in[2], in[2], vp);
    if (!L.local) {
        mv(*L.k_conv_proj, qx_in[1], in[1], kd);
        mv(*L.v_conv_proj, qx_in[2], in[2], vd);
    }
    conv(S.hist_k, kp, w32(*L.k_conv), kk, L.local ? nullptr : kd, kvn);
    conv(S.hist_v, vp, w32(*L.v_conv), vv, L.local ? nullptr : vd, kvn);
    IkClipArgs c{q,   kk, vv,  r,         w32(*L.q_clip), w32(*L.rel_clip), L.local ? nullptr : sc("tau", 1), 1, nh,
                 nkv, hd, rel, h.qk_clip, h.rel_clip,     h.rms_eps};
    launch_ik_clip_qkvr(c, nullptr);
    note("Qcur", v.slot, q, (size_t)nh * hd);
    note("Kcur", v.slot, kk, kvn);
    note("Vcur", v.slot, vv, kvn);
    note("Rcur", v.slot, r, (size_t)nh * rel);
    const int64_t slot = L.local ? pos % ring_len : pos;
    k_ik_kv_store<<<(kvn + 127) / 128, 128>>>(kk, vv, S.kc.as<uint16_t>(), S.vc.as<uint16_t>(), slot, kvn);
}

void IkForward::Impl::attention(const Inkling2Visit& v, float* in[3], float* out) {
    const Inkling2Layer& L = m.layers()[v.layer];
    IkSlot& S = slots[v.slot];
    const int nh = (int)h.n_head, hd = (int)h.head_dim;
    attention_core(v, in);
    float* o = sc("attn", (size_t)nh * hd);
    IkAttnArgs a{sc("q", 0),
                 sc("r", 0),
                 sc("sink", 0),
                 S.kc.as<uint16_t>(),
                 S.vc.as<uint16_t>(),
                 w32(*L.rel_bias),
                 sc("part_o", (size_t)nh * kIkSplits * hd),
                 sc("part_m", (size_t)nh * kIkSplits),
                 sc("part_s", (size_t)nh * kIkSplits),
                 o,
                 nh,
                 (int)h.n_head_kv,
                 hd,
                 (int)h.rel,
                 (int)h.rel_extent,
                 1,
                 L.local ? (int)h.window : 0,
                 L.local ? ring_len : 0,
                 pos};
    launch_ik_attention(a, nullptr);
    k_ik_gate_mul<<<(unsigned)((nh * hd + 255) / 256), 256>>>(o, sc("g", 0), (int64_t)nh * hd);
    quantize(qx_o, o, nh * hd, 1);
    float* proj = sc("oproj", h.d);
    mv(*L.o, qx_o, o, proj);
    conv(S.hist_o, proj, w32(*L.post_conv), out, nullptr, (int)h.d);
}

void IkForward::Impl::moe(const Inkling2Layer& L, float* y, float* out) {
    const int d = (int)h.d, ff = (int)h.expert_ff, nu = (int)h.n_used;
    const MoeWeights& w = L.moe;
    quantize(qx_y, y, d, 1);
    int* ids = reinterpret_cast<int*>(sc("ids", (size_t)nu));
    float* wts = sc("wts", (size_t)nu);
    launch_ik_route(
        {y, w32(*w.router), w32(*w.router_bias), ids, wts, d, (int)h.n_expert, nu, 1, 1e-20f, h.expert_scale}, nullptr);
    kern::MatvecArgs a{};
    a.xq = qx_y.xq.as<int8_t>(), a.meta = qx_y.meta.as<kern::Q8Meta>(), a.exp_ids = ids, a.n_used = nu, a.n_work = nu;
    a.nb = 1, a.x_div = nu, a.k = d, a.out_rows = 2 * ff, a.w = raw(*w.gate_exps).as<uint8_t>(),
    a.y = sc("gu", (size_t)nu * 2 * ff);
    a.row_bytes = type_row_bytes(w.gate_exps->type, d), a.exp_bytes = a.row_bytes * 2 * ff;
    kern::launch_matvec(w.gate_exps->type, a, nullptr);
    float* act = sc("act", (size_t)nu * ff);
    k_ik_situ<<<(unsigned)((nu * ff + 255) / 256), 256>>>(a.y, act, ff, nu, h.situ_gate, h.situ_up);
    quantize(qx_act, act, ff, nu);
    kern::MatvecArgs b = a;
    b.xq = qx_act.xq.as<int8_t>(), b.meta = qx_act.meta.as<kern::Q8Meta>(), b.x_div = 1, b.k = ff, b.out_rows = d;
    b.w = raw(*w.down_exps).as<uint8_t>(), b.y = sc("ey", (size_t)nu * d);
    b.row_bytes = type_row_bytes(w.down_exps->type, ff), b.exp_bytes = b.row_bytes * d;
    kern::launch_matvec(w.down_exps->type, b, nullptr);
    k_ik_moe_combine<<<(unsigned)((d + 255) / 256), 256>>>(b.y, wts, out, d, nu, 1);
    if (trace) {
        std::vector<int> chosen((size_t)nu);
        cuda_check(cudaMemcpy(chosen.data(), ids, (size_t)nu * 4, cudaMemcpyDeviceToHost), "experts");
        trace->experts.push_back(chosen);
    }
}

void IkForward::Impl::run_visit(const Inkling2Visit& v) {
    const Inkling2Layer& L = m.layers()[v.layer];
    const size_t d = h.d;
    begin_visit(v);
    float* cur = sc("cur", d);
    float* in[3] = {sc("in0", d), sc("in1", d), sc("in2", d)};
    attention_inputs(v, in);
    float* x = sc("x", d);
    attention(v, in, x);
    note("attn_out", v.slot, x, d);
    if (v.pushes_block) {  // a new residual stream starts: the attention output stands alone
        DevBuf& b = blocks[(size_t)n_blocks++];
        if (!b.bytes()) b.alloc(d * 4);
        copy(b.as<float>(), cur, d);
    } else {
        k_ik_add<<<(unsigned)((d + 255) / 256), 256>>>(x, cur, (int64_t)d);
    }
    note("ffn_inp", v.slot, x, d);
    float* ffn_inp = sc("ffn_inp", d);
    copy(ffn_inp, x, d);
    float* y = sc("y", d);
    mix(block_ptrs(), x, w32(*L.ffn_res_query), 1, y);
    if (v.messages) control(L.loop, 3, y, sc("msg", 4 * d) + 3 * d);
    rms(y, L.ffn_norm);
    float* f = sc("f", d);
    moe(L, y, f);
    float* fc = sc("fc", d);
    conv(slots[v.slot].hist_f, f, w32(*L.ffn_post_conv), fc, nullptr, (int)d);
    note("ffn_out", v.slot, fc, d);
    k_ik_add<<<(unsigned)((d + 255) / 256), 256>>>(fc, ffn_inp, (int64_t)d);
    note("l_out", v.slot, fc, d);
    copy(cur, fc, d);
    if (trace && trace->want_named) {
        std::vector<float> r(d);
        cuda_check(cudaMemcpy(r.data(), fc, d * 4, cudaMemcpyDeviceToHost), "residual");
        trace->residual.push_back(r);
    }
}

}  // namespace tona::cuda
