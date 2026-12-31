// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/inkling2/pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/metal/guards.h"
#include "backends/metal/host_math.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/models/inkling2/shape_check.h"
#include "base/env.h"
#include "models/inkling/kv_format.h"

namespace tona::metal::ink {

namespace {

MTLSize n1(uint64_t x) { return MTLSizeMake(x, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

// Bits per value of the global visits' quantized rows (8 or 4), 0 for F16. inkling_kv_commit8 takes one scale per 32
// values as the simd_max of one simdgroup, so it needs simdgroups of 32 lanes; another width is refused, never written
// with wrong scales.
uint32_t quant_kv_bits(Device& dev, const Inkling2Hparams& h) {
    const inkling::KvFormat f = inkling::kv_format_for(h);
    if (!tona::kv8::is_quantized(f)) return 0u;
    if (dev.pipe("inkling_kv_commit8").threadExecutionWidth != 32)
        throw std::runtime_error(std::string("TONA_KV_FORMAT=") + tona::kv8::state_name(f) +
                                 " needs SIMD groups of 32 lanes on this GPU; use f16");
    return (uint32_t)tona::kv8::row_format_of(f).k_bits;
}
}  // namespace

Pass::Pass(Device& dev, Weights& w, const Inkling2LoopModel& m, int64_t max_ctx, int cap)
    : dev_(dev),
      w_(w),
      m_(m),
      h_(m.hp()),
      max_ctx_(max_ctx),
      cap_(std::max(cap, BMAX)),
      rcap_(h_.window + (uint32_t)BMAX),
      hcap_((h_.conv > 0 ? h_.conv - 1u : 0u) + (uint32_t)BMAX),
      max_blk_(h_.res_block ? h_.n_layer / h_.res_block + 2u : 0u) {
    check_shapes(h_);
    sched_ = h_.schedule();
    mvc_.mma = env::integer("TONA_METAL_MMA", 1) != 0 && !env::flag("TONA_DETERMINISTIC");
    mvc_.mma_tokens = env::flag("TONA_METAL_MMA_WIDE") ? 16 : 8;
    mvc_.mv5 = env::integer("TONA_METAL_MV5", 1) != 0;
    mvc_.mvg_split = (uint32_t)std::max<int64_t>(0, env::integer("TONA_METAL_MVG_SPLIT", 0));
    mvc_.vocab = h_.vocab;
    mvc_.n_used = h_.n_used;
    moe_group_fast_ = env::integer("TONA_METAL_MOE_GROUP_FAST", 1) != 0;
    attn_splitk_ = env::integer("TONA_METAL_INK_SPLITK", 1) != 0;
    kv_bits_ = quant_kv_bits(dev, h_);

    const uint64_t d = h_.d, nq = (uint64_t)h_.n_head * h_.head_dim, nkv = (uint64_t)h_.n_head_kv * h_.head_dim;
    const uint64_t used = h_.n_used;
    auto pt = [&](uint64_t n) { return dev.floats(n * (uint64_t)cap_); };
    cur_ = pt(d), prelude_ = pt(d), bank_out_ = pt(d), xn_ = pt(d);
    blocks_ = pt((uint64_t)max_blk_ * d), bank_ = pt((uint64_t)max_blk_ * d);
    msgs_ = pt(4u * d), ain_ = pt(3u * d);
    ctrl_in_ = pt(2u * d), ctrl_gate_ = pt(h_.gate_rank), ctrl_gain_ = pt(d), ctrl_forget_ = pt(d);
    q_ = pt(nq), k_raw_ = pt(nkv), v_raw_ = pt(nkv), k_ = pt(nkv), v_ = pt(nkv);
    kd_ = pt((uint64_t)h_.n_head_kv * h_.conv), vd_ = pt((uint64_t)h_.n_head_kv * h_.conv);
    r_ = pt((uint64_t)h_.n_head * h_.rel), sink_ = pt(h_.n_head);
    o_ = pt(nq), gate_ = pt(nq), attn_raw_ = pt(d), attn_out_ = pt(d);
    ffn_inp_ = pt(d), ffn_in_ = pt(d), ffn_out_ = pt(d), moe_raw_ = pt(d);
    rlogits_ = pt(h_.n_expert), ids_ = pt(used), ew_ = pt(used);
    gu_ = pt(used * 2u * h_.expert_ff), act_ = pt(used * h_.expert_ff), eout_ = pt(used * d);
    tok_ = pt(1), tau_ = pt(1), nan_ = dev.floats(1);
    goff_ = dev.floats(h_.n_expert + 1), perm_ = pt(used), glist_ = pt(used);
    attn_part_ = dev.floats((uint64_t)BMAX * h_.n_head * INK_ATTN_PARTS * 130u);
    if (h_.vocab > h_.vocab_real) logits_pad_ = dev.floats((uint64_t)std::max(BMAX, 64) * h_.vocab);

    kv_idx_.assign(sched_.size(), -1);
    int n_loc = 0, n_glob = 0;
    for (const Inkling2Visit& v : sched_) kv_idx_[v.slot] = h_.is_local(v.layer) ? n_loc++ : n_glob++;
}

State Pass::make_state() {
    State s;
    const uint64_t kv_dim = (uint64_t)h_.n_head_kv * h_.head_dim;
    const uint64_t loc_f = (uint64_t)rcap_ * kv_dim;  // 2 * kv_dim halfs == kv_dim floats
    s.kv_cap = kv_first_step(max_ctx_);
    const uint64_t glob_f = (kv_visit_bytes(s.kv_cap) + 3) / 4;
    const uint64_t hkv_f = (uint64_t)hcap_ * kv_dim, hd_f = (uint64_t)hcap_ * h_.d;
    const uint32_t nv = (uint32_t)sched_.size();
    s.live.hist_k.resize(nv), s.live.hist_v.resize(nv), s.live.hist_o.resize(nv), s.live.hist_f.resize(nv);
    s.saved.hist_k.resize(nv), s.saved.hist_v.resize(nv), s.saved.hist_o.resize(nv), s.saved.hist_f.resize(nv);
    for (const Inkling2Visit& v : sched_) {
        s.live.hist_k[v.slot] = dev_.floats(hkv_f), s.saved.hist_k[v.slot] = dev_.floats(hkv_f);
        s.live.hist_v[v.slot] = dev_.floats(hkv_f), s.saved.hist_v[v.slot] = dev_.floats(hkv_f);
        s.live.hist_o[v.slot] = dev_.floats(hd_f), s.saved.hist_o[v.slot] = dev_.floats(hd_f);
        s.live.hist_f[v.slot] = dev_.floats(hd_f), s.saved.hist_f[v.slot] = dev_.floats(hd_f);
        if (h_.is_local(v.layer)) {
            s.live.local_kv.push_back(dev_.floats(loc_f));
            s.saved.local_kv.push_back(dev_.floats(loc_f));
        } else {
            s.global_kv.push_back(dev_.floats(glob_f));
        }
    }
    return s;
}

void Pass::write_tau(int64_t pos, int nb, int row0) {
    for (int t = 0; t < nb; t++) {
        const float ratio = std::max(1.0f, (float)(pos + t + 1) / (float)h_.log_floor);
        tau_.f32()[row0 + t] = 1.0f + h_.log_alpha * std::log(ratio);
    }
}

void Pass::begin(id<MTLComputeCommandEncoder> enc, const PassIn& in) {
    if (in.nb < 1 || in.nb > (in.prefill ? cap_ : BMAX)) throw std::logic_error("Metal: pass width out of range");
    validate_tokens(in.tokens, in.nb, h_.vocab_real);
    gemm_ = in.prefill;
    n_blocks_ = 0, prelude_blocks_ = 0, bank_n_ = 0;
    for (int t = 0; t < in.nb; t++) tok_.i32()[t] = in.tokens[t];
    if (in.n_batch > 0) {
        for (int j = 0; j < in.n_batch; j++) {
            if (in.batch[j].pos + in.batch[j].nb > max_ctx_) throw std::runtime_error("Metal: context full");
            write_tau(in.batch[j].pos, in.batch[j].nb, in.batch[j].row0);
        }
    } else {
        if (in.pos + in.nb > max_ctx_) throw std::runtime_error("Metal: context full");
        write_tau(in.pos, in.nb);
    }
    nan_.i32()[0] = 0;
    Dispatch d{enc, dev_};
    const Mat te = w_.mat(m_.tok_embd());
    d.run("gather_" + te.kernel_type, {te.w, tok_, cur_}, GatherParams{h_.d, te.row_bytes, 1},
          MTLSizeMake(ceil_div(h_.d / 8, 64), in.nb, 1), n1(64));
    bar(d);
    d.run("rms_rows", {cur_, cur_, w_.vec(m_.tok_embd_norm())}, NormParams{h_.d, h_.d, h_.d, h_.d, 1, 1, h_.rms_eps, 1},
          n1(in.nb), n1(256));
    bar(d);
}

MvConfig Pass::mv_config() const {
    MvConfig c = mvc_;
    c.gemm = gemm_;
    return c;
}

void Pass::mv(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, int nb) { metal::mv(d, mv_config(), w, x, y, nb); }

void Pass::copy(Dispatch& d, const Buf& src, const Buf& dst, uint32_t n) {
    d.run("inkling_copy", {src, dst}, u32(n), n1(ceil_div(n, 256)), n1(256));
}

void Pass::add(Dispatch& d, const Buf& a, const Buf& b, const Buf& dst, uint32_t n) {
    d.run("inkling_add", {a, b, dst}, u32(n), n1(ceil_div(n, 256)), n1(256));
}

void Pass::depth_mix(Dispatch& d, const DepthOp& op) {
    const InklingDepthParams p{
        h_.d, (uint32_t)op.nb, (uint32_t)cap_, op.n_blk, op.nq, 1e-6f, 1.0f / std::sqrt((float)h_.d)};
    d.run("inkling_depth_mix", {op.blocks, op.cur, w_.vec(op.query), op.out}, p, n1(op.nb), n1(256));
}

void Pass::controller(Dispatch& d, const Inkling2Loop& lp, int c, const Buf& cur, const Buf& msg, int nb) {
    d.run("inkling_ctrl_in", {cur, msg, ctrl_in_}, u32(h_.d), n1(nb), n1(256));
    bar(d);
    mv(d, w_.mat(lp.down[c]), ctrl_in_, ctrl_gate_, nb);
    bar(d);
    mv(d, w_.mat(lp.gain[c]), ctrl_gate_, ctrl_gain_, nb);
    mv(d, w_.mat(lp.forget[c]), ctrl_gate_, ctrl_forget_, nb);
    bar(d);
    const uint32_t n = h_.d * (uint32_t)nb;
    d.run("inkling_ctrl_apply", {cur, msg, ctrl_gain_, ctrl_forget_}, u32(n), n1(ceil_div(n, 256)), n1(256));
    bar(d);
}

void Pass::conv_run(Dispatch& d, State& st, const PassIn& in, const ConvOp& op) {
    const float sc = 1.0f / std::sqrt((float)((op.dyn ? 2u : 1u) * h_.conv + 1u));
    const Buf wb = w_.vec(op.w);
    auto run_one = [&](const Slice& s) {
        const Buf xb = op.x.at((uint64_t)s.row0 * op.ch * 4), yb = op.y.at((uint64_t)s.row0 * op.ch * 4);
        const Buf db = op.dyn ? op.dyn->at((uint64_t)s.row0 * op.n_heads * h_.conv * 4) : xb;
        const Buf& hb = (s.st->live.*(op.ring))[op.slot];
        const InklingConvParams p{op.ch,          h_.conv, op.n_heads,       (uint32_t)s.pos,
                                  (uint32_t)s.nb, hcap_,   op.dyn ? 1u : 0u, sc};
        d.run("inkling_short_conv", {xb, hb, wb, db, yb}, p, n1(ceil_div((uint64_t)s.nb * op.ch, 256)), n1(256));
    };
    if (in.n_batch == 0) {
        run_one({&st, in.pos, in.nb, 0});
    } else {
        for (int j = 0; j < in.n_batch; j++)
            run_one({in.batch[j].st, in.batch[j].pos, in.batch[j].nb, in.batch[j].row0});
    }
}

void Pass::conv_commit(Dispatch& d, State& st, const PassIn& in, const ConvOp& op) {
    auto run_one = [&](const Slice& s) {
        if ((uint32_t)s.nb + h_.conv - 1u <= hcap_) return;
        const Buf xb = op.x.at((uint64_t)s.row0 * op.ch * 4);
        const Buf& hb = (s.st->live.*(op.ring))[op.slot];
        const InklingConvParams p{op.ch,          h_.conv, op.n_heads,       (uint32_t)s.pos,
                                  (uint32_t)s.nb, hcap_,   op.dyn ? 1u : 0u, 0.0f};
        const uint32_t nw = std::min<uint32_t>((uint32_t)s.nb, hcap_);
        d.run("inkling_conv_commit", {xb, hb}, p, n1(ceil_div((uint64_t)nw * op.ch, 256)), n1(256));
    };
    if (in.n_batch == 0) {
        run_one({&st, in.pos, in.nb, 0});
    } else {
        for (int j = 0; j < in.n_batch; j++)
            run_one({in.batch[j].st, in.batch[j].pos, in.batch[j].nb, in.batch[j].row0});
    }
}

void Pass::conv_all(Dispatch& d, State& st, const PassIn& in, const ConvOp& op) {
    conv_run(d, st, in, op);
    bar(d);
    conv_commit(d, st, in, op);
}

namespace {
bool use_ink_tiled_prefill(bool gemm, const Inkling2Hparams& h, bool mma) {
    return gemm && h.head_dim == 128u && h.n_head / h.n_head_kv == 3u && mma;
}

void run_ink_attend_kernel(Dispatch& d, std::initializer_list<Buf> bufs, const InklingAttnParams& p,
                           bool tiled_prefill) {
    const uint32_t nh = p.nh, nkv = p.nkv, hd = p.hd;
    if (tiled_prefill) {
        d.run("inkling_attend_prefill_128", bufs, p, MTLSizeMake(ceil_div((uint64_t)p.nb, 16), nkv, 1), n1(192));
    } else {
        d.run(hd == 128u ? "inkling_attend_128" : "inkling_attend", bufs, p, MTLSizeMake(p.nb, nkv, 1),
              n1(32ull * (nh / nkv)));
    }
}
struct AttnCache {
    bool local;
    uint32_t kv_bits;  // 0: F16 cells
    uint32_t cells;    // positions of the cache buffer: the ring or the context
};

InklingAttnParams ink_attn_params(const Inkling2Hparams& h, AttnCache c, int64_t pos, int nb) {
    return {h.n_head,     h.n_head_kv,       h.head_dim,     h.rel,
            h.rel_extent, h.window,          c.cells,        (uint32_t)pos,
            (uint32_t)nb, c.local ? 1u : 0u, INK_ATTN_PARTS, 1.0f / std::sqrt((float)h.head_dim),
            c.kv_bits};
}
}  // namespace

void Pass::attend_slice(Dispatch& d, const Inkling2Layer& L, int kvi, const Buf& rb, bool tiled_pf, const Slice& s) {
    const uint32_t nh = h_.n_head, nkv = h_.n_head_kv, hd = h_.head_dim;
    const Buf qb = q_.at((uint64_t)s.row0 * nh * hd * 4), ob = o_.at((uint64_t)s.row0 * nh * hd * 4);
    const Buf kb = k_.at((uint64_t)s.row0 * nkv * hd * 4), vb = v_.at((uint64_t)s.row0 * nkv * hd * 4);
    const Buf r_b = r_.at((uint64_t)s.row0 * nh * h_.rel * 4), sb = sink_.at((uint64_t)s.row0 * nh * 4);
    const Buf& kvb = L.local ? s.st->live.local_kv[kvi] : s.st->global_kv[kvi];
    const uint32_t kv_bits = L.local ? 0u : kv_bits_;
    const bool kv8 = kv_bits != 0u;
    const InklingAttnParams p =
        ink_attn_params(h_, {L.local, kv_bits, L.local ? rcap_ : (uint32_t)max_ctx_}, s.pos, s.nb);
    if (kv8) {  // every position of the pass goes into the cache first, the attention then reads only the cache
        d.run("inkling_kv_commit8", {kb, vb, kvb}, p, MTLSizeMake(s.nb, nkv, 2), n1(32));
        bar(d);
    }
    if (attn_splitk_ && !gemm_ && s.nb <= BMAX && hd == 128u) {
        const uint32_t max_parts = ink_attn_max_parts((uint32_t)s.pos, (uint32_t)s.nb, h_.window, L.local ? 1u : 0u);
        const MTLSize grid = MTLSizeMake(max_parts, nkv, s.nb);
        if (kv8)  // the quantized rows a tile at a time (kernels/inkling_attend_q.metal), the same bits
            d.run("inkling_attend_part_q", {qb, r_b, sb, rb, kvb, attn_part_}, p, grid, n1(32ull * (nh / nkv)));
        else
            d.run("inkling_attend_part", {qb, r_b, sb, rb, kvb, kb, vb, attn_part_}, p, grid, n1(32ull * (nh / nkv)));
        bar(d);
        d.run("inkling_attend_join", {attn_part_, ob}, p, MTLSizeMake(nh, s.nb, 1), n1(128));
    } else {
        run_ink_attend_kernel(d, {qb, r_b, sb, rb, kvb, kb, vb, ob}, p, tiled_pf);
        bar(d);
    }
    if (kv8) return;
    const uint32_t nw = L.local ? std::min<uint32_t>((uint32_t)s.nb, rcap_) : (uint32_t)s.nb;
    d.run("inkling_kv_commit", {kb, vb, kvb}, p, n1(ceil_div((uint64_t)nw * nkv * hd, 256)), n1(256));
}

void Pass::attend_all(Dispatch& d, State& st, const PassIn& in, const Inkling2Layer& L, uint32_t slot) {
    const int kvi = kv_idx_[slot];
    const Buf rb = w_.vec(L.rel_bias);
    const bool tiled_pf = use_ink_tiled_prefill(gemm_, h_, mvc_.mma);
    if (in.n_batch == 0) {
        attend_slice(d, L, kvi, rb, tiled_pf, {&st, in.pos, in.nb, 0});
    } else {
        for (int j = 0; j < in.n_batch; j++) {
            if (j > 0) bar(d);
            attend_slice(d, L, kvi, rb, tiled_pf, {in.batch[j].st, in.batch[j].pos, in.batch[j].nb, in.batch[j].row0});
        }
    }
}

void Pass::moe(Dispatch& d, const MoeWeights& w, int nb) {
    const Mat router = w_.mat(w.router);
    const uint32_t used = h_.n_used, slots = used * (uint32_t)nb, n_expert = router.rows;
    mv(d, router, ffn_in_, rlogits_, nb);
    bar(d);
    d.run("inkling_route_sig_norm", {rlogits_, w_.vec(w.router_bias), ids_, ew_, nan_},
          InklingRouteParams{n_expert, used, 1e-20f, h_.expert_scale}, n1(nb), n1(1024));
    bar(d);
    const bool grouped = gemm_ || nb > 1;
    const uint32_t gsplit = gemm_ ? gemm_moe_split(slots, n_expert) : 0u;
    if (grouped) {
        d.run(moe_group_fast_ ? "moe_group_fast" : "moe_group", {ids_, goff_, perm_, glist_},
              GroupParams{n_expert, slots, gemm_ ? gsplit : mvc_.mvg_split}, n1(1), n1(1024));
        bar(d);
    }
    const Groups g{goff_, perm_, glist_};
    MvConfig c = mv_config();
    c.gemm_split = gsplit;
    mv_experts(d, c, w_.mat(w.gate_exps), ffn_in_, gu_, {{slots, ids_, h_.d, used, grouped, {}}, g});
    bar(d);
    d.run("inkling_situ", {gu_, act_}, InklingSituParams{h_.expert_ff, slots, h_.situ_gate, h_.situ_up},
          n1(ceil_div((uint64_t)slots * h_.expert_ff, 256)), n1(256));
    bar(d);
    mv_experts(d, c, w_.mat(w.down_exps), act_, eout_, {{slots, ids_, h_.expert_ff, 1, grouped, {}}, g});
    bar(d);
    d.run("inkling_moe_sum", {eout_, ew_, moe_raw_}, SumParams{h_.d, used, (uint32_t)nb},
          n1(ceil_div((uint64_t)h_.d * (uint32_t)nb, 256)), n1(256));
    bar(d);
}

void Pass::attn_inputs(Dispatch& d, const Inkling2Layer& L, const Inkling2Visit& v, int nb) {
    const uint32_t d_dim = h_.d, unb = (uint32_t)nb;
    const uint64_t blk_bytes = (uint64_t)cap_ * d_dim * 4;
    const Buf in0 = ain_, in1 = ain_.at(blk_bytes), in2 = ain_.at(2u * blk_bytes);
    if (L.attn_res_query) {
        depth_mix(d, {blocks_, cur_, ain_, L.attn_res_query, n_blocks_, L.local ? 1u : 3u, nb});
        if (L.local && v.messages) {
            bar(d);
            d.run("inkling_copy2", {in0, in1, in2}, u32(d_dim * unb), n1(ceil_div(uint64_t{d_dim} * unb, 256)),
                  n1(256));
        }
    } else {
        copy(d, cur_, in0, d_dim * unb);
        if (!L.local || v.messages)
            d.run("inkling_copy2", {cur_, in1, in2}, u32(d_dim * unb), n1(ceil_div(uint64_t{d_dim} * unb, 256)),
                  n1(256));
    }
    bar(d);
    if (v.messages) {
        controller(d, L.loop, 0, in0, msgs_, nb);
        controller(d, L.loop, 1, in1, msgs_.at(blk_bytes), nb);
        controller(d, L.loop, 2, in2, msgs_.at(2u * blk_bytes), nb);
    }
    const NormParams np{d_dim, d_dim, d_dim, d_dim, 1, 1, h_.rms_eps, 1.0f};
    if (L.local) {
        const Buf nw = w_.vec(L.attn_norm);
        d.run("rms_rows", {in0, in0, nw}, np, n1(nb), n1(256));
        if (v.messages) {
            d.run("rms_rows", {in1, in1, nw}, np, n1(nb), n1(256));
            d.run("rms_rows", {in2, in2, nw}, np, n1(nb), n1(256));
        }
        bar(d);
        return;
    }
    d.run("rms_rows", {in0, in0, w_.vec(L.q_inp_norm)}, np, n1(nb), n1(256));
    d.run("rms_rows", {in1, in1, w_.vec(L.k_inp_norm)}, np, n1(nb), n1(256));
    d.run("rms_rows", {in2, in2, w_.vec(L.v_inp_norm)}, np, n1(nb), n1(256));
    bar(d);
}

void Pass::attn_step(Dispatch& d, State& st, const PassIn& in, const Inkling2Layer& L, const Inkling2Visit& v) {
    const uint32_t nb = (uint32_t)in.nb, d_dim = h_.d, nh = h_.n_head, nkv = h_.n_head_kv, hd = h_.head_dim;
    const uint64_t blk_bytes = (uint64_t)cap_ * d_dim * 4;
    const Buf in0 = ain_;
    const Buf k_in = (L.local && !v.messages) ? in0 : ain_.at(blk_bytes);
    const Buf v_in = (L.local && !v.messages) ? in0 : ain_.at(2u * blk_bytes);
    mv(d, w_.mat(L.q), in0, q_, in.nb);
    mv(d, w_.mat(L.rel), in0, r_, in.nb);
    mv(d, w_.mat(L.sink), in0, sink_, in.nb);
    mv(d, w_.mat(L.k), k_in, k_raw_, in.nb);
    mv(d, w_.mat(L.v), v_in, v_raw_, in.nb);
    if (!L.local) mv(d, w_.mat(L.k_conv_proj), k_in, kd_, in.nb), mv(d, w_.mat(L.v_conv_proj), v_in, vd_, in.nb);
    mv(d, w_.mat(L.gate), in0, gate_, in.nb);
    bar(d);
    const ConvOp k_op{k_raw_, k_, L.k_conv, L.local ? nullptr : &kd_, &RingState::hist_k, v.slot, nkv * hd, nkv};
    const ConvOp v_op{v_raw_, v_, L.v_conv, L.local ? nullptr : &vd_, &RingState::hist_v, v.slot, nkv * hd, nkv};
    conv_run(d, st, in, k_op);
    conv_run(d, st, in, v_op);
    const uint32_t gt = L.local ? 0u : 1u;
    d.run("inkling_clip_rows", {q_, w_.vec(L.q_clip), tau_}, InklingClipParams{hd, nh, nb, 1, gt, h_.qk_clip},
          n1((uint64_t)nh * nb), n1(256));
    d.run("inkling_clip_rows", {r_, w_.vec(L.rel_clip), tau_}, InklingClipParams{h_.rel, nh, nb, 1, gt, h_.rel_clip},
          n1((uint64_t)nh * nb), n1(256));
    bar(d);
    conv_commit(d, st, in, k_op);
    conv_commit(d, st, in, v_op);
    d.run("inkling_clip_rows", {k_, k_, tau_}, InklingClipParams{hd, nkv, nb, 0, 0, h_.qk_clip}, n1((uint64_t)nkv * nb),
          n1(256));
    d.run("rms_rows", {v_, v_, v_}, NormParams{hd, hd, hd, hd, 0, 1, h_.rms_eps, 1.0f}, n1((uint64_t)nkv * nb),
          n1(256));
    bar(d);
    attend_all(d, st, in, L, v.slot);
    bar(d);
    const uint32_t nqo = nh * hd * nb;
    d.run("inkling_mul_sigmoid", {o_, gate_}, u32(nqo), n1(ceil_div(nqo, 256)), n1(256));
    bar(d);
    mv(d, w_.mat(L.o), o_, attn_raw_, in.nb);
    bar(d);
    conv_all(d, st, in, {attn_raw_, attn_out_, L.post_conv, nullptr, &RingState::hist_o, v.slot, d_dim, 0});
    bar(d);
}

void Pass::set_feat_targets(const std::vector<int64_t>& tl) {
    dspark_check_target_layers(tl, static_cast<int64_t>(sched_.size()));
    feat_targets_ = tl;
    feat_buf_ = dev_.floats((uint64_t)tl.size() * (uint64_t)cap_ * (uint64_t)h_.d);
    if (feat_buf_.b) std::memset(feat_buf_.b.contents, 0, feat_buf_.b.length);
}

void Pass::capture_feat(Dispatch& d, int visit_idx, const Buf& src, int nb) {
    for (size_t k = 0; k < feat_targets_.size(); k++) {
        if (feat_targets_[k] == (int64_t)visit_idx) {
            const uint64_t off = (uint64_t)k * (uint64_t)nb * (uint64_t)h_.d * 4;
            copy(d, src, feat_buf_.at(off), (uint32_t)nb * h_.d);
        }
    }
}

void Pass::visit(id<MTLComputeCommandEncoder> enc, State& st, const PassIn& in, uint32_t vi) {
    Dispatch d{enc, dev_};
    const Inkling2Visit& v = sched_[vi];
    const Inkling2Layer& L = m_.layers()[v.layer];
    const uint32_t nb = (uint32_t)in.nb, d_dim = h_.d;
    const uint64_t blk_bytes = (uint64_t)cap_ * d_dim * 4;
    if (vi == h_.loop_start) {
        copy(d, cur_, prelude_, d_dim * nb);
        prelude_blocks_ = n_blocks_;
        bar(d);
    }
    if (v.starts_pass) {
        bank_n_ = n_blocks_ > prelude_blocks_ + 1u ? n_blocks_ - (prelude_blocks_ + 1u) : 0u;
        for (uint32_t i = 0; i < bank_n_; i++)
            copy(d, blocks_.at((prelude_blocks_ + 1u + i) * blk_bytes), bank_.at(i * blk_bytes), d_dim * nb);
        copy(d, cur_, bank_out_, d_dim * nb);
        bar(d);
        copy(d, prelude_, cur_, d_dim * nb);
        bar(d);
        n_blocks_ = prelude_blocks_;
    }
    if (v.messages) depth_mix(d, {bank_, bank_out_, msgs_, L.loop.msg_query, bank_n_, 4, in.nb});
    attn_inputs(d, L, v, in.nb);
    attn_step(d, st, in, L, v);
    if (v.pushes_block) {
        copy(d, cur_, blocks_.at((uint64_t)n_blocks_++ * blk_bytes), d_dim * nb);
        copy(d, attn_out_, ffn_inp_, d_dim * nb);
    } else {
        add(d, attn_out_, cur_, ffn_inp_, d_dim * nb);
    }
    bar(d);
    depth_mix(d, {blocks_, ffn_inp_, ffn_in_, L.ffn_res_query, n_blocks_, 1, in.nb});
    bar(d);
    if (v.messages) controller(d, L.loop, 3, ffn_in_, msgs_.at(3u * blk_bytes), in.nb);
    d.run("rms_rows", {ffn_in_, ffn_in_, w_.vec(L.ffn_norm)},
          NormParams{d_dim, d_dim, d_dim, d_dim, 1, 1, h_.rms_eps, 1}, n1(nb), n1(256));
    bar(d);
    moe(d, L.moe, in.nb);
    conv_all(d, st, in, {moe_raw_, ffn_out_, L.ffn_post_conv, nullptr, &RingState::hist_f, v.slot, d_dim, 0});
    bar(d);
    add(d, ffn_out_, ffn_inp_, cur_, d_dim * nb);
    bar(d);
    if (!feat_targets_.empty()) {
        capture_feat(d, (int)vi, cur_, in.nb);
        bar(d);
    }
}

void Pass::softcap(Dispatch& d, const Buf& src, const Buf& dst, int nb) {
    const InklingSoftcapParams p{h_.vocab, h_.vocab_real, (uint32_t)nb, h_.final_softcap};
    d.run("inkling_softcap", {src, dst}, p, n1(ceil_div((uint64_t)nb * h_.vocab_real, 256)), n1(256));
}

void Pass::finish(id<MTLComputeCommandEncoder> enc, const PassIn& in) {
    Dispatch d{enc, dev_};
    depth_mix(d, {blocks_, cur_, xn_, m_.output_res_query(), n_blocks_, 1, in.nb});
    bar(d);
    d.run("rms_rows", {xn_, xn_, w_.vec(m_.output_norm())}, NormParams{h_.d, h_.d, h_.d, h_.d, 1, 1, h_.rms_eps, 1.0f},
          n1(in.nb), n1(256));
    bar(d);
    if (!feat_targets_.empty()) capture_feat(d, (int)sched_.size(), xn_, in.nb);
    if (in.logits.b) {
        const Buf raw = h_.vocab > h_.vocab_real ? logits_pad_ : in.logits;
        mv(d, w_.mat(m_.output()), xn_, raw, in.nb);
        bar(d);
        softcap(d, raw, in.logits, in.nb);
    }
}

void Pass::head(id<MTLComputeCommandEncoder> enc, int t0, int n, const Buf& logits) {
    Dispatch d{enc, dev_};
    const Buf raw = h_.vocab > h_.vocab_real ? logits_pad_ : logits;
    mv(d, w_.mat(m_.output()), xn_.at((uint64_t)t0 * h_.d * 4), raw, n);
    bar(d);
    softcap(d, raw, logits, n);
}

}  // namespace tona::metal::ink
