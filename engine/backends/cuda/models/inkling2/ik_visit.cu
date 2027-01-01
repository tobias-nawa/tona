// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One visit of the Inkling forward (IkForward::Impl): the inputs of the attention (depth mix, controllers, norms), the
// attention with its convolutions, clips, bias and sink, the residual rule of the blocks, the MoE and its convolution.
#include <algorithm>
#include <cmath>

#include "backends/cuda/kernels/inkling/ik_attn.h"
#include "backends/cuda/kernels/inkling/ik_attn_tc.h"
#include "backends/cuda/kernels/inkling/ik_conv.h"
#include "backends/cuda/kernels/inkling/ik_head.h"
#include "backends/cuda/kernels/inkling/ik_moe.h"
#include "backends/cuda/models/inkling2/ik_impl.h"
#include "backends/cuda/models/inkling2/ik_shape_check.h"

namespace tona::cuda {

namespace {

static_assert(static_cast<int>(kIkShapeMaxExperts) == kIkMaxExperts);
static_assert(static_cast<int>(kIkShapeMaxUsed) == kIkMaxUsed);

bool tensor_needs_q8_fallback(const TensorInfo* t, int k) {
    return t && ik_type_needs_q8(t->type) && !ik_experts_use_gemm(t->type, k, (int)t->dims[1]);
}

// The cache of a slot into the arguments of the clip or the attention kernel: the int8 cache or the F16 pair
struct CacheKind {
    bool kv_int8, local;
    tona::kv8::RowFormat fmt;
    int64_t row0;      // the first row of the conversation that runs (a ring is not shifted)
    size_t row8, kvn;  // bytes of an int8 row, values of an F16 row
    bool int8() const { return kv_int8 && !local; }  // the global visits of a model with quantized rows
    size_t shift() const { return local ? 0 : (size_t)row0; }
};

CacheKind cache_kind(const IkForward::Impl& I, bool local) {
    const int nkv = (int)I.h.n_head_kv, hd = (int)I.h.head_dim;
    return {I.kv_int8,
            local,
            kv8::row_format_of(I.kv_fmt),
            I.row0,
            (size_t)kv8::row_bytes(nkv, hd, kv8::row_format_of(I.kv_fmt)),
            (size_t)nkv * (size_t)hd};
}

void bind_cache(IkClipArgs& c, IkSlot& S, CacheKind k) {
    if (k.int8()) {
        c.kv8 = S.kv8.as<uint8_t>() + k.shift() * k.row8, c.kv8_fmt = k.fmt;
    } else {
        c.kc = S.kc.as<uint16_t>() + k.shift() * k.kvn, c.vc = S.vc.as<uint16_t>() + k.shift() * k.kvn;
    }
}

void bind_cache(IkAttnArgs& a, const IkSlot& S, CacheKind k) {
    if (k.int8()) a.kv8 = S.kv8.as<uint8_t>() + k.shift() * k.row8, a.kv8_fmt = k.fmt, a.kc = a.vc = nullptr;
}

bool attn_in_needs_q8(const Inkling2Layer& L, int d) {
    const TensorInfo* ts[] = {
        L.q, L.k, L.v, L.gate, L.rel, L.sink, L.local ? nullptr : L.k_conv_proj, L.local ? nullptr : L.v_conv_proj};
    for (const TensorInfo* t : ts)
        if (tensor_needs_q8_fallback(t, d)) return true;
    return false;
}

}  // namespace

void IkForward::Impl::begin_visit(const Inkling2Visit& v) {
    const size_t d = nt * h.d;  // all vectors of the pass: [token][d]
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
            if (b.bytes() < d * 4) {
                if (b.bytes() > 0) invalidate_graphs();
                b.alloc(d * 4);
            }
            copy(b.as<float>(), blocks[(size_t)i].as<float>(), d);
        }
        copy(sc("bank_out", d), cur, d);
        copy(cur, sc("prelude", d), d);
        n_blocks = prelude_blocks;
    }
    if (!v.messages) return;
    std::vector<const float*> bp;
    for (int i = 0; i < n_bank; ++i) bp.push_back(bank[(size_t)i].as<float>());
    flush_msg_mix();
    // Held back: it does not depend on the attention mix of this visit, so both go out in one launch
    msg_mix = mix_args(bp, sc("bank_out", d), w32(*m.layers()[v.layer].loop.msg_query), 4, sc("msg", 4 * d));
    has_msg_mix = true;
}

// The depth mix of the attention inputs (with the input norms when no controller follows); in[j] point into one
// buffer of three vectors
void IkForward::Impl::attention_mix(const Inkling2Visit& v, float* in[3]) {
    const Inkling2Layer& L = m.layers()[v.layer];
    const size_t d = nt * h.d;
    float* cur = sc("cur", d);
    float* base = sc("in", 3 * d);
    for (int j = 0; j < 3; ++j) in[j] = base + (size_t)j * d;
    const TensorInfo* norms[3] = {L.q_inp_norm, L.k_inp_norm, L.v_inp_norm};
    const TensorInfo* local_norm[3] = {L.attn_norm, nullptr, nullptr};
    if (!L.attn_res_query) {
        flush_msg_mix();
        for (int j = 0; j < 3; ++j) copy(in[j], cur, d);
        return;
    }
    const bool fused_norm = !v.messages;  // the norm (and quantize) rides in the mix when no controller follows
    IkMixArgs attn_mix = mix_args(block_ptrs(), cur, w32(*L.attn_res_query), L.local ? 1 : 3, base,
                                  fused_norm ? (L.local ? local_norm : norms) : nullptr);
    if (fused_norm) attach_mix_quant(attn_mix, qx_in);
    if (has_msg_mix) {
        has_msg_mix = false;
        launch_ik_depth_mix_pair(msg_mix, attn_mix, st);
        prof.mark(kKindMix);
    } else {
        flush_msg_mix();
        launch_ik_depth_mix(attn_mix, st);
        prof.mark(kKindMix);
    }
    if (L.local && v.messages)
        for (int j = 1; j < 3; ++j) copy(in[j], in[0], d);
}

// The inputs of Q, K and V: depth mix, controllers in the later passes, input norms. A local layer without messages
// feeds the same input to all three: they alias in[0] then and no copies are made.
void IkForward::Impl::attention_inputs(const Inkling2Visit& v, float* in[3]) {
    const Inkling2Layer& L = m.layers()[v.layer];
    const size_t d = nt * h.d;
    prof.mark(kPartBegin);
    attention_mix(v, in);
    prof.mark(kPartMix);
    if (v.messages) {  // the q, k and v controllers in one launch
        IkCtlBatch b{};
        for (int j = 0; j < 3; ++j) b.item[j] = ctl_args(L.loop, j, in[j], sc("msg", 4 * d) + (size_t)j * d, j);
        b.n = 3;
        launch_ik_controllers(b, st);
        prof.mark(kKindCtl);
    }
    prof.mark(kPartCtl);
    const TensorInfo* norms[3] = {L.q_inp_norm, L.k_inp_norm, L.v_inp_norm};
    if (!L.attn_res_query || v.messages) {
        IkNorm3Args n3{};
        n3.d = (int)h.d, n3.eps = h.rms_eps;
        for (int j = 0; j < 3; ++j) {
            const TensorInfo* wt = L.local ? L.attn_norm : norms[j];
            n3.x[j] = in[j], n3.weight[j] = wt ? w32(*wt) : nullptr;
        }
        bind_quant(qx_in, 3 * nt, n3.xq, n3.meta, n3.xh);
        launch_ik_rmsnorm3(n3, nt, st);
        prof.mark(kKindRms);
    }
    if (L.local && !v.messages && L.attn_res_query) in[1] = in[2] = in[0];
}

// Q, K, V, R, sink and the output gate from the inputs; K and V through their convolutions; the clips; the KV cache
void IkForward::Impl::attention_core(const Inkling2Visit& v, float* in[3]) {
    const Inkling2Layer& L = m.layers()[v.layer];
    IkSlot& S = slots[v.slot];
    const int nh = (int)h.n_head, nkv = (int)h.n_head_kv, hd = (int)h.head_dim, rel = (int)h.rel, kvn = nkv * hd;
    const bool shared = in[1] == in[0];
    // Wide passes fused F16 conversion into attention_inputs; narrow passes (or wide non-GEMM shapes) quantize Q8 here
    if (!wide_pass || attn_in_needs_q8(L, (int)h.d)) quantize_q8(qx_in, in[0], (int)h.d, (shared ? 1 : 3) * nt);
    const int vi[3] = {0, shared ? 0 : 1, shared ? 0 : 2};
    const size_t T = (size_t)nt, conv_dyn = (size_t)h.conv * h.n_head_kv;
    float *q = sc("q", T * nh * hd), *r = sc("r", T * nh * rel), *kp = sc("kp", T * kvn), *vp = sc("vp", T * kvn);
    float *kk = sc("kk", T * kvn), *vv = sc("vv", T * kvn), *kd = sc("kd", T * conv_dyn), *vd = sc("vd", T * conv_dyn);
    // The K chain, the V chain and the output gate run on side streams (one graph branch each) while Q, R and the
    // sink run here; they join before the clips (K, V) and before the gate multiplication (gate)
    struct StreamRestore {
        cudaStream_t& cur;
        cudaStream_t orig;
        ~StreamRestore() { cur = orig; }
    };
    {
        StreamRestore restore{st, st};
        fork();
        st = side_streams[kSideK].get();
        mv(*L.k, qx_in, vi[1], in[1], kp);
        if (!L.local) mv(*L.k_conv_proj, qx_in, vi[1], in[1], kd);
        {
            IkConvArgs ca = conv_args(S.hist_k, kp, w32(*L.k_conv), kk, L.local ? nullptr : kd, kvn);
            if (!wide_pass) ca.trail = S.trail_k.as<float>();
            run_conv(ca);
        }
        st = side_streams[kSideV].get();
        mv(*L.v, qx_in, vi[2], in[2], vp);
        if (!L.local) mv(*L.v_conv_proj, qx_in, vi[2], in[2], vd);
        {
            IkConvArgs ca = conv_args(S.hist_v, vp, w32(*L.v_conv), vv, L.local ? nullptr : vd, kvn);
            if (!wide_pass) ca.trail = S.trail_v.as<float>();
            run_conv(ca);
        }
        st = side_streams[kSideG].get();
        mv(*L.gate, qx_in, 0, in[0], sc("g", T * nh * hd));
    }
    mv(*L.q, qx_in, 0, in[0], q);
    mv(*L.rel, qx_in, 0, in[0], r);
    mv(*L.sink, qx_in, 0, in[0], sc("sink", T * nh));
    join(kSideK), join(kSideV);
    prof.mark(kPartQkv);
    IkClipArgs c{q,   kk, vv,  r,         w32(*L.q_clip), w32(*L.rel_clip), L.local ? nullptr : sc("tau", T), nt, nh,
                 nkv, hd, rel, h.qk_clip, h.rel_clip,     h.rms_eps};
    bind_cache(c, S, cache_kind(*this, L.local));
    c.pos = pos_dev.as<int64_t>(), c.fast = wide_pass, c.ring = L.local ? ring_len : 0;
    launch_ik_clip_qkvr(c, st);
    prof.mark(kKindClip);
    prof.mark(kPartConvClip);
    note("Qcur", v.slot, q, (size_t)nh * hd);
    note("Kcur", v.slot, kk, kvn);
    note("Vcur", v.slot, vv, kvn);
    note("Rcur", v.slot, r, (size_t)nh * rel);
}

void IkForward::Impl::attention(const Inkling2Visit& v, float* in[3], float* out) {
    const Inkling2Layer& L = m.layers()[v.layer];
    IkSlot& S = slots[v.slot];
    const int nh = (int)h.n_head, hd = (int)h.head_dim;
    attention_core(v, in);
    const size_t T = (size_t)nt;
    // A wide pass has few keys per query and many queries: fewer splits (nt * splits stays within the buffers the
    // graph of the narrow passes was captured with)
    const int splits = nt <= 8 ? kIkSplits : std::max(1, std::min(kIkSplits, 8 * kIkSplits / nt));
    float* o = sc("attn", T * nh * hd);
    if (qx_o.ensure(T * nh * hd)) invalidate_graphs();
    join(kSideG);  // the merge multiplies by the gate and quantizes
    IkAttnArgs a{sc("q", 0),
                 sc("r", 0),
                 sc("sink", 0),
                 S.kc.as<uint16_t>() + f16_shift(L.local),
                 S.vc.as<uint16_t>() + f16_shift(L.local),
                 w32(*L.rel_bias),
                 sc("part_o", T * nh * splits * hd),
                 sc("part_m", T * nh * splits),
                 sc("part_s", T * nh * splits),
                 o,
                 nh,
                 (int)h.n_head_kv,
                 hd,
                 (int)h.rel,
                 (int)h.rel_extent,
                 nt,
                 L.local ? (int)h.window : 0,
                 L.local ? ring_len : 0,
                 pos,
                 pos_dev.as<int64_t>(),
                 sc("g", 0),
                 wide_pass ? nullptr : qx_o.xq.as<int8_t>(),
                 wide_pass ? nullptr : qx_o.meta.as<kern::Q8Meta>(),
                 splits};
    bind_cache(a, S, cache_kind(*this, L.local));
    // TONA_IK_ATTN_SIMT=1: the SIMT kernel also for wide passes (test switch for A/B runs)
    static const bool simt = env::flag("TONA_IK_ATTN_SIMT");
    if (wide_pass && !simt && ik_attention_tc_supported(a))
        launch_ik_attention_tc(a, st);
    else
        launch_ik_attention(a, st);
    prof.mark(kKindAttn);
    prof.mark(kPartAttn);
    if (wide_pass) {
        to_half(qx_o, o, T * nh * hd);
        if (tensor_needs_q8_fallback(L.o, nh * hd)) quantize_q8(qx_o, o, nh * hd, nt);
    }
    float* proj = sc("oproj", T * h.d);
    mv(*L.o, qx_o, 0, o, proj);
    IkConvArgs ca = conv_args(S.hist_o, proj, w32(*L.post_conv), out, nullptr, (int)h.d);
    if (!trace && !v.pushes_block) ca.add = sc("cur", T * h.d);  // the residual add rides in the convolution
    if (!wide_pass) ca.trail = S.trail_o.as<float>();
    run_conv(ca);
    prof.mark(kPartOproj);
}

void IkForward::Impl::prepare_down_act(const float* gu, uint32_t down_type, kern::MatvecArgs& b,
                                       const __half*& xh_out) {
    const int ff = (int)h.expert_ff, nw = b.n_work;
    const IkExpertActMode mode = ik_down_act_mode(wide_pass, down_type, ff, (int)h.d);
    const unsigned blocks = static_cast<unsigned>(((size_t)nw * ff + 255) / 256);
    b.xq = nullptr, b.meta = nullptr, b.xf = nullptr, xh_out = nullptr;
    if (mode == IkExpertActMode::Half) {
        if (qx_act.ensure_half((size_t)nw * ff)) invalidate_graphs();
        __half* xh = qx_act.xh.as<__half>();
        k_ik_situ_quant<<<blocks, 256, 0, st>>>({gu, nullptr, nullptr, ff, nw, h.situ_gate, h.situ_up, xh});
        xh_out = xh;
    } else if (mode == IkExpertActMode::Q8) {
        if (qx_act.ensure((size_t)nw * ff)) invalidate_graphs();
        k_ik_situ_quant<<<blocks, 256, 0, st>>>(
            {gu, qx_act.xq.as<int8_t>(), qx_act.meta.as<kern::Q8Meta>(), ff, nw, h.situ_gate, h.situ_up, nullptr});
        b.xq = qx_act.xq.as<int8_t>();
        b.meta = qx_act.meta.as<kern::Q8Meta>();
    } else {
        float* act_f = sc("act_f", (size_t)nw * ff);
        k_ik_situ<<<blocks, 256, 0, st>>>(gu, act_f, ff, nw, h.situ_gate, h.situ_up);
        b.xf = act_f;
    }
    prof.mark(kKindMisc);
}

void IkForward::Impl::moe(uint32_t layer, const Inkling2Layer& L, float* y, float* out) {
    const int d = (int)h.d, ff = (int)h.expert_ff, nu = (int)h.n_used, nw = nt * nu;  // nw: (token, expert) pairs
    const MoeWeights& w = L.moe;
    const bool wide_gate = wide_pass && ik_experts_use_gemm(w.gate_exps->type, d, 2 * ff);
    const bool wide_down = wide_pass && ik_experts_use_gemm(w.down_exps->type, ff, d);
    // Wide GEMM passes fused F16 conversion into run_visit; quantized matvec fallbacks quantize Q8 here
    if (!wide_gate && ik_type_needs_q8(w.gate_exps->type)) quantize_q8(qx_y, y, d, nt);
    prof.mark(kPartQuantY);
    int* ids = reinterpret_cast<int*>(sc("ids", (size_t)nw));
    float* wts = sc("wts", (size_t)nw);
    const __nv_bfloat16* rb = w16(*w.router);
    IkRouteArgs ra{y,
                   rb ? nullptr : w32(*w.router),
                   w32(*w.router_bias),
                   ids,
                   wts,
                   d,
                   (int)h.n_expert,
                   nu,
                   nt,
                   1e-20f,
                   h.expert_scale,
                   rb};
    launch_ik_route(ra, sc("route_score", (size_t)h.n_expert * nt), sc("route_key", (size_t)h.n_expert * nt),
                    row_part(st), st, wide_pass);
    prof.mark(kPartRoute);
    if (!capturing) probe.begin(st);
    kern::MatvecArgs a{};
    a.xq = qx_y.xq.as<int8_t>(), a.meta = qx_y.meta.as<kern::Q8Meta>(), a.xf = y, a.exp_ids = ids, a.n_used = nu,
    a.n_work = nw;
    a.nb = 1, a.x_div = nu, a.k = d, a.out_rows = 2 * ff;
    a.exp_ptrs = exp_ptrs(layer, *w.gate_exps);
    exp_host_range(*w.gate_exps, a.host_lo, a.host_hi);
    a.w = a.exp_ptrs ? nullptr : raw(*w.gate_exps).as<uint8_t>();
    a.y = sc("gu", (size_t)nw * 2 * ff);
    a.row_bytes = type_row_bytes(w.gate_exps->type, d), a.exp_bytes = a.row_bytes * 2 * ff;
    if (wide_gate || wide_down) group_experts(ids, nw);
    launch_experts_ringed(w.gate_exps->type, a, wide_gate ? qx_y.xh.as<__half>() : nullptr, *w.gate_exps, false);
    prof.mark(kKindMv);
    kern::MatvecArgs b = a;
    b.x_div = 1, b.k = ff, b.out_rows = d;
    b.exp_ptrs = exp_ptrs(layer, *w.down_exps);
    exp_host_range(*w.down_exps, b.host_lo, b.host_hi);
    b.w = b.exp_ptrs ? nullptr : raw(*w.down_exps).as<uint8_t>();
    b.y = sc("ey", (size_t)nw * d);
    b.row_bytes = type_row_bytes(w.down_exps->type, ff), b.exp_bytes = b.row_bytes * d;
    const __half* down_xh = nullptr;
    prepare_down_act(a.y, w.down_exps->type, b, down_xh);
    launch_experts_ringed(w.down_exps->type, b, down_xh, *w.down_exps, true);
    prof.mark(kKindMv);
    if (out) {  // otherwise the combine is part of the FFN convolution
        k_ik_moe_combine<<<(unsigned)(((size_t)nt * d + 255) / 256), 256, 0, st>>>(b.y, wts, out, d, nu, nt);
        prof.mark(kKindMisc);
    }
    if (!capturing)
        probe.end(st, ids, nw, nt, vram_experts_for(layer), (w.gate_exps->bytes + w.down_exps->bytes) / h.n_expert);
    prof.mark(kPartExperts);
    if (trace) {
        std::vector<int> chosen((size_t)nu);
        cuda_check(cudaMemcpy(chosen.data(), ids, (size_t)nu * 4, cudaMemcpyDeviceToHost), "experts");
        trace->experts.push_back(chosen);
    }
}

void IkForward::Impl::forward_body() {
    if (!skip_tok_norm) rms(sc("cur", nt * h.d), m.tok_embd_norm(), nt);
    n_blocks = n_bank = prelude_blocks = 0;
    ring_begin_pass();
    for (size_t vi = 0; vi < sched.size(); ++vi) {
        ring_before_visit(vi);
        run_visit(sched[vi]);
        if (wddm_flush_stride > 0 && !capturing && wide_pass && nt >= 512 &&
            ((vi + 1) % static_cast<size_t>(wddm_flush_stride) == 0) && (vi + 1 < sched.size()))
            cuda_check(cudaStreamSynchronize(st), "ik wddm flush");
    }
    ring_end_pass();
    capture_final_tap();
    head(n_logits);
}

void IkForward::Impl::run_visit(const Inkling2Visit& v) {
    const Inkling2Layer& L = m.layers()[v.layer];
    const size_t d = nt * h.d;
    begin_visit(v);
    float* cur = sc("cur", d);
    capture_tap((int64_t)v.index, cur);
    float* in[3];
    attention_inputs(v, in);
    prof.mark(kPartInputs);
    float* x = sc("x", d);
    attention(v, in, x);
    note("attn_out", v.slot, x, d);
    if (v.pushes_block) {  // a new residual stream starts: the attention output stands alone
        DevBuf& b = blocks[(size_t)n_blocks++];
        if (b.bytes() < d * 4) {
            if (b.bytes() > 0) invalidate_graphs();
            b.alloc(d * 4);
        }
        copy(b.as<float>(), cur, d);
    } else if (trace) {
        k_ik_add<<<(unsigned)((d + 255) / 256), 256, 0, st>>>(x, cur, (int64_t)d);
    }
    note("ffn_inp", v.slot, x, d);
    // Last visit with no logits (prefill chunk): cur is discarded; only the last conv-1 tokens are needed to update
    // hist_f for the next pass (research/77-inkling-speed.md lever 6).
    const bool tail_only = can_tail_only(v);
    const int n_all = nt;
    if (tail_only) {
        const int tail = (int)h.conv - 1;
        tok_off = n_all - tail, nt = tail;
    }
    float* y = sc("y", (size_t)nt * h.d);
    const TensorInfo* ffn_norm[3] = {L.ffn_norm, nullptr, nullptr};
    const bool ffn_fused = !v.messages;
    IkMixArgs fm = mix_args(block_ptrs(), x, w32(*L.ffn_res_query), 1, y, ffn_fused ? ffn_norm : nullptr);
    if (ffn_fused) attach_mix_quant(fm, qx_y);
    flush_msg_mix();
    launch_ik_depth_mix(fm, st);
    prof.mark(kKindMix);
    if (!ffn_fused) {
        if (v.messages) control(L.loop, 3, y, sc("msg", 4 * d) + 3 * d + (size_t)tok_off * h.d);
        rms(y, L.ffn_norm, nt, &qx_y);
    }
    prof.mark(kPartResid);
    if (!trace) {  // combine, convolution and residual add in one kernel
        moe(v.layer, L, y, nullptr);
        IkConvArgs ca = conv_args(slots[v.slot].hist_f, nullptr, w32(*L.ffn_post_conv), cur, nullptr, (int)h.d);
        ca.ey = sc("ey", 0), ca.wts = sc("wts", 0), ca.n_used = (int)h.n_used;
        ca.add = x + (size_t)tok_off * h.d;
        if (!wide_pass) ca.trail = slots[v.slot].trail_f.as<float>();
        run_conv(ca);
        if (tail_only) nt = n_all, tok_off = 0;
        prof.mark(kPartFfnConv);
        return;
    }
    float* f = sc("f", d);
    moe(v.layer, L, y, f);
    float* fc = sc("fc", d);
    conv(slots[v.slot].hist_f, f, w32(*L.ffn_post_conv), fc, nullptr, (int)h.d);
    note("ffn_out", v.slot, fc, d);
    k_ik_add3<<<(unsigned)((d + 255) / 256), 256, 0, st>>>(fc, x, cur, (int64_t)d);  // l_out is the new stream
    prof.mark(kKindMisc);
    note("l_out", v.slot, cur, d);
    prof.mark(kPartFfnConv);
    std::vector<float> r(d);
    cuda_check(cudaMemcpy(r.data(), cur, d * 4, cudaMemcpyDeviceToHost), "residual");
    trace->residual.push_back(r);
}

}  // namespace tona::cuda
