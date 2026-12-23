// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/ministral3/pass.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "backends/metal/guards.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/models/ministral3/shape_check.h"
#include "backends/metal/switches.h"
#include "base/env.h"
#include "models/kv_int8.h"
#include "models/ministral3/kv_format.h"

namespace tona::metal::m3 {

namespace {

MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

bool can_fuse_qkv(bool gemm, int nb, const Mat& mq, const Mat& mk) {
    return !gemm && nb <= 4 && mq.kernel_type == "Q4K" && mk.kernel_type == "Q4K" && mq.rows % 16 == 0 &&
           mk.rows % 16 == 0 && mq.k % 256 == 0;
}

}  // namespace

Pass::Pass(Device& dev, Weights& w, const Mistral3Model& m, int64_t max_ctx, int cap)
    : dev_(dev),
      w_(w),
      m_(m),
      h_(m.hp()),
      max_ctx_(max_ctx),
      cap_(std::max(cap, BMAX)),
      kv_fp16_(env::integer("TONA_METAL_KV_FP16", 1) != 0),
      attn_multi_(attn_multi_from_env()),
      attn_mb_(attn_mb_from_env(4, 4)),
      attn_sizer_(attn_slice_from_env()) {
    const Mistral3Hparams& h = h_;
    check_shapes(h);
    inv_freq_ = h_.yarn_inv_freqs();
    mvc_ = {false, mma_from_env(), mma_tokens_from_env(), mv5_from_env(), mvg_split_from_env(), h.vocab, 1};

    const uint64_t d = h.d, nq = (uint64_t)h.n_head * h.head_dim, nkv = (uint64_t)h.n_head_kv * h.head_dim;
    auto per_token = [&](uint64_t n) { return dev.floats(n * (uint64_t)cap_); };
    R_ = per_token(d), xn_ = per_token(d), y_ = per_token(d);
    // +16 tail-tile slack rows for 8x8/16x8 simdgroup prefill loads
    q_ = dev.floats(nq * (uint64_t)(cap_ + 16)), k_ = per_token(nkv), v_ = per_token(nkv);
    o_ = dev.floats(nq * (uint64_t)(cap_ + 16));
    g_ = per_token(h.d_ff), u_ = per_token(h.d_ff);
    attn_part_ = dev.floats((uint64_t)BMAX * h.n_head * ATTN_GPARTS * (h.head_dim + 2));
    tok_ = per_token(1);
    cs_q_ = per_token(h.n_rot), cs_k_ = per_token(h.n_rot), qscale_ = per_token(1);
    if (ministral3::kv_format_for(h) == ministral3::KvFormat::K8V4)
        throw std::runtime_error(
            "TONA_MINISTRAL_KV=k8v4 (packed 4-bit values) is not implemented on Metal; use int8 or f16");
    kv8_ = kv_fp16_ && ministral3::kv_format_for(h) == ministral3::KvFormat::Int8;
    if (kv8_) {
        ks8_ = per_token(nkv), vs8_ = per_token(nkv);
        if (cap_ > BMAX) {  // a wide pass reads F16 tiles: the int8 layer is dequantized into these first
            const uint64_t elems = (uint64_t)max_ctx_ * h.n_head_kv * h.head_dim;
            kf16_ = dev.floats(ceil_div(elems, 2)), vf16_ = dev.floats(ceil_div(elems, 2));
        }
    }
}

State Pass::make_state() {
    const Mistral3Hparams& h = h_;
    State s;
    const uint64_t elems = (uint64_t)max_ctx_ * h.n_head_kv * h.head_dim;
    const uint64_t floats = kv_fp16_ ? ceil_div(elems, 2) : elems;
    s.kv_k.reserve(h.n_layer);
    s.kv_v.reserve(h.n_layer);
    for (uint32_t l = 0; l < h.n_layer; l++) {
        if (kv8_) {  // one buffer of rows per layer
            const uint64_t bytes = (uint64_t)max_ctx_ * tona::kv8::row_bytes((int)h.n_head_kv, (int)h.head_dim);
            s.kv_k.push_back(dev_.floats(ceil_div(bytes, 4)));
            continue;
        }
        s.kv_k.push_back(dev_.floats(floats));
        s.kv_v.push_back(dev_.floats(floats));
    }
    return s;
}

void Pass::write_positions(int64_t pos, int nb, int row0) {
    const uint32_t n_rot = h_.n_rot, half = n_rot / 2;
    for (int t = 0; t < nb; t++) {
        const int64_t p = pos + t;
        const float qs = h_.llama4_attn_scale(p);
        qscale_.f32()[row0 + t] = qs;
        float* dq = cs_q_.f32() + (size_t)(row0 + t) * n_rot;
        float* dk = cs_k_.f32() + (size_t)(row0 + t) * n_rot;
        for (uint32_t i = 0; i < half; i++) {
            const double ang = (double)p * inv_freq_[i];
            const float c = (float)std::cos(ang);
            const float s = (float)std::sin(ang);
            dk[i] = c, dk[half + i] = s;
            dq[i] = c * qs, dq[half + i] = s * qs;
        }
    }
}

void Pass::begin(id<MTLComputeCommandEncoder> enc, const PassIn& in) {
    if (in.nb < 1 || in.nb > (in.prefill ? cap_ : BMAX)) throw std::logic_error("Metal: pass width out of range");
    validate_tokens(in.tokens, in.nb, h_.vocab);
    gemm_ = in.prefill;
    for (int t = 0; t < in.nb; t++) tok_.i32()[t] = in.tokens[t];
    if (in.n_batch > 0) {
        for (int j = 0; j < in.n_batch; j++) {
            if (in.batch[j].pos + in.batch[j].nb > max_ctx_) throw std::runtime_error("Metal: context full");
            write_positions(in.batch[j].pos, in.batch[j].nb, in.batch[j].row0);
        }
    } else {
        if (in.pos + in.nb > max_ctx_) throw std::runtime_error("Metal: context full");
        write_positions(in.pos, in.nb);
    }
    Dispatch d{enc, dev_};
    const Mat te = w_.mat(m_.tok_embd());
    d.run("gather_" + te.kernel_type, {te.w, tok_, R_}, GatherParams{h_.d, te.row_bytes, 1},
          MTLSizeMake(ceil_div(h_.d / 8, 64), in.nb, 1), n1(64));
    bar(d);
    rms_norm(d, R_, m_.layers()[0].attn_norm, xn_, in.nb);
    bar(d);
}

void Pass::layer(id<MTLComputeCommandEncoder> enc, State& st, const PassIn& in, uint32_t l) {
    Dispatch d{enc, dev_};
    const Mistral3Layer& L = m_.layers()[l];
    attention(d, L, l, st, in);
    add_rms_norm(d, y_, L.ffn_norm, xn_, in.nb);
    ffn(d, L, in.nb);
    const T next = (l + 1 < h_.n_layer) ? m_.layers()[l + 1].attn_norm : m_.output_norm();
    add_rms_norm(d, y_, next, xn_, in.nb);
}

void Pass::finish(id<MTLComputeCommandEncoder> enc, const PassIn& in) {
    Dispatch d{enc, dev_};
    if (in.logits.b) mv(d, w_.mat(m_.output()), xn_, in.logits, in.nb);
}

void Pass::head(id<MTLComputeCommandEncoder> enc, int t0, int n, const Buf& logits) {
    Dispatch d{enc, dev_};
    mv(d, w_.mat(m_.output()), xn_.at((uint64_t)t0 * h_.d * 4), logits, n);
}

MvConfig Pass::mv_config() const {
    MvConfig c = mvc_;
    c.gemm = gemm_;
    return c;
}

void Pass::mv(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, int nb) {
    if (!gemm_ && nb <= 4 && w.k % 256 == 0 && (w.kernel_type == "Q4K" || w.kernel_type == "Q6K")) {
        const bool q4 = w.kernel_type == "Q4K";
        const std::string kn = (q4 ? "m3_mv_q4k_b" : "m3_mv_q6k_b") + std::to_string(nb);
        d.run(kn, {w.w, x, y}, M3MvParams{w.rows, w.k, w.row_bytes}, n1(ceil_div(w.rows, 16)), n1(128));
        return;
    }
    metal::mv(d, mv_config(), w, x, y, nb);
}

void Pass::rms_norm(Dispatch& d, const Buf& x, T w, const Buf& y, int nb) {
    const NormParams p{h_.d, h_.d, h_.d, h_.d, 1u, 1u, h_.rms_eps, 1.0f};
    d.run("rms_rows", {x, y, w_.vec(w)}, p, n1(nb), n1(256));
}

void Pass::add_rms_norm(Dispatch& d, const Buf& a, T w, const Buf& y, int nb) {
    const NormParams p{h_.d, h_.d, h_.d, h_.d, 1u, 1u, h_.rms_eps, 1.0f};
    d.run("add_rms_rows", {R_, a, y, w_.vec(w)}, p, n1(nb), n1(256));
    bar(d);
}

void Pass::swiglu(Dispatch& d, const Buf& g, const Buf& u, uint32_t n) {
    if (n % 4 == 0) {
        const uint32_t n4 = n / 4;
        d.run("swiglu_v4", {g, u}, n4, n1(ceil_div(n4, 256)), n1(256));
    } else {
        d.run("swiglu", {g, u}, n, n1(ceil_div(n, 256)), n1(256));
    }
}

void Pass::rope_and_kv(Dispatch& d, uint32_t l, State& st, const PassIn& in) {
    const uint32_t nh = h_.n_head, nkv = h_.n_head_kv, hd = h_.head_dim, n_rot = h_.n_rot;
    const uint32_t threads = (hd + 1) / 2;
    const uint64_t row_elems = (uint64_t)nkv * hd;
    const uint64_t elem_b = kv_fp16_ ? 2 : 4;
    if (in.n_batch == 0) {
        const M3RopeParams p{nh, nkv, hd, n_rot, (uint32_t)in.nb};
        const std::string kn = kv_fp16_ ? "m3_rope_norm_qkv_f16" : "m3_rope_norm_qkv_f32";
        if (kv8_) {  // the f32 variant leaves the rotated K in ks8_ and a copy of V in vs8_; the commit quantizes them
            d.run("m3_rope_norm_qkv_f32", {q_, k_, v_, cs_q_, cs_k_, qscale_, ks8_, vs8_}, p,
                  MTLSizeMake(nh + nkv, in.nb, 1), n1(threads));
            bar(d);
            commit_kv8(d, l, st, in);
            return;
        }
        const Buf kc = st.kv_k[l].at((uint64_t)in.pos * row_elems * elem_b);
        const Buf vc = st.kv_v[l].at((uint64_t)in.pos * row_elems * elem_b);
        d.run(kn, {q_, k_, v_, cs_q_, cs_k_, qscale_, kc, vc}, p, MTLSizeMake(nh + nkv, in.nb, 1), n1(threads));
        return;
    }
    const M3RopeParams pq{nh, nkv, hd, n_rot, (uint32_t)in.nb};
    d.run("m3_rope_norm_q", {q_, cs_q_, qscale_}, pq, MTLSizeMake(nh, in.nb, 1), n1(threads));
    const std::string kn = kv_fp16_ && !kv8_ ? "m3_rope_norm_kv_f16" : "m3_rope_norm_kv_f32";
    for (int j = 0; j < in.n_batch; j++) {
        const BatchSlot& b = in.batch[j];
        const M3RopeParams pk{nh, nkv, hd, n_rot, (uint32_t)b.nb};
        const Buf ks = k_.at((uint64_t)b.row0 * row_elems * 4);
        const Buf vs = v_.at((uint64_t)b.row0 * row_elems * 4);
        const Buf cs = cs_k_.at((uint64_t)b.row0 * n_rot * 4);
        if (kv8_) {
            d.run(kn,
                  {ks, vs, cs, ks8_.at((uint64_t)b.row0 * row_elems * 4), vs8_.at((uint64_t)b.row0 * row_elems * 4)},
                  pk, MTLSizeMake(nkv, b.nb, 1), n1(threads));
            continue;
        }
        const Buf kc = b.st->kv_k[l].at((uint64_t)b.pos * row_elems * elem_b);
        const Buf vc = b.st->kv_v[l].at((uint64_t)b.pos * row_elems * elem_b);
        d.run(kn, {ks, vs, cs, kc, vc}, pk, MTLSizeMake(nkv, b.nb, 1), n1(threads));
    }
    if (!kv8_) return;
    bar(d);
    for (int j = 0; j < in.n_batch; j++) {
        const BatchSlot& b = in.batch[j];
        const M3Kv8Params pc{nkv, hd, (uint32_t)b.nb, (uint32_t)b.pos};
        d.run("m3_kv8_commit",
              {ks8_.at((uint64_t)b.row0 * row_elems * 4), vs8_.at((uint64_t)b.row0 * row_elems * 4), b.st->kv_k[l]}, pc,
              MTLSizeMake(b.nb, nkv, 2), n1(32));
    }
}

// K and V of the pass (rotated, float) into the int8 rows of layer l: one simdgroup per (token, KV head, K or V)
void Pass::commit_kv8(Dispatch& d, uint32_t l, State& st, const PassIn& in) {
    const M3Kv8Params pc{h_.n_head_kv, h_.head_dim, (uint32_t)in.nb, (uint32_t)in.pos};
    d.run("m3_kv8_commit", {ks8_, vs8_, st.kv_k[l]}, pc, MTLSizeMake(in.nb, h_.n_head_kv, 2), n1(32));
}

void Pass::attend_decode_one(Dispatch& d, uint32_t l, const AttnSlice& s) {
    const uint32_t nh = h_.n_head, nkv = h_.n_head_kv, hd = h_.head_dim, nq = nh * hd;
    const float scale = 1.0f / std::sqrt((float)hd);
    const AttnGParams p{nh, nkv, hd, (uint32_t)(s.pos + 1), ATTN_GPARTS, (uint32_t)s.nb, nq, scale};
    if (kv8_) {  // one kernel for any pass width, token t of the pass is the z index
        d.run("m3_attend_gpart_kv8", {s.q, s.st->kv_k[l], attn_part_}, p, MTLSizeMake(attn_gparts_of(p), nkv, s.nb),
              n1(32ull * (nh / nkv)));
        bar(d);
        d.run("attend_gjoin_plain", {s.q, attn_part_, s.o}, p, MTLSizeMake(nh, s.nb, 1), n1(256));
        bar(d);
        return;
    }
    const std::string base = kv_fp16_ ? "attend_gpart_plain_f16" : "attend_gpart_plain";
    if (attn_multi_ && s.nb > 1) {
        const uint64_t p_stride = (uint64_t)nh * ATTN_GPARTS * (hd + 2) * 4;
        for (int t0 = 0, B = 1; t0 < s.nb; t0 += B) {
            const uint32_t n0 = (uint32_t)(s.pos + t0 + 1), ps = attn_gpart_size(n0);
            B = 1;
            const int lim = std::min(attn_mb_, s.nb - t0);
            while (B < lim && attn_gpart_size(n0 + (uint32_t)B) == ps) B++;
            const AttnGParams sub{nh, nkv, hd, n0, ATTN_GPARTS, (uint32_t)B, nq, scale};
            const Buf qt = s.q.at((uint64_t)t0 * nq * 4), pt = attn_part_.at((uint64_t)t0 * p_stride);
            const std::string kn = B == 1 ? base : base + "_m" + std::to_string(B);
            d.run(kn, {qt, s.st->kv_k[l], s.st->kv_v[l], pt}, sub, MTLSizeMake(attn_gparts_of(sub), nkv, 1),
                  n1(32ull * (nh / nkv)));
        }
    } else {
        d.run(base, {s.q, s.st->kv_k[l], s.st->kv_v[l], attn_part_}, p, MTLSizeMake(attn_gparts_of(p), nkv, s.nb),
              n1(32ull * (nh / nkv)));
    }
    bar(d);
    d.run("attend_gjoin_plain", {s.q, attn_part_, s.o}, p, MTLSizeMake(nh, s.nb, 1), n1(256));
    bar(d);
}

void Pass::attend_decode(Dispatch& d, uint32_t l, State& st, const PassIn& in) {
    if (in.n_batch == 0) return attend_decode_one(d, l, {&st, in.pos, in.nb, q_, o_});
    const uint64_t nq = (uint64_t)h_.n_head * h_.head_dim;
    for (int j = 0; j < in.n_batch; j++) {
        const BatchSlot& b = in.batch[j];
        attend_decode_one(d, l,
                          {b.st, b.pos, b.nb, q_.at((uint64_t)b.row0 * nq * 4), o_.at((uint64_t)b.row0 * nq * 4)});
    }
}

// Cells [0, cells) of the int8 rows of a layer as F16 K and V tiles: the F16 prefill attention reads them
void Pass::dequantize_kv8(Dispatch& d, const Buf& rows, uint64_t cells) {
    if (!kf16_.b) throw std::logic_error("Metal mistral3: int8 cache prefill without F16 tiles");
    const uint32_t nkv = h_.n_head_kv, hd = h_.head_dim;
    const M3Kv8Params pd{nkv, hd, (uint32_t)cells, 0};
    d.run("m3_kv8_to_f16", {rows, kf16_, vf16_}, pd, n1(ceil_div(cells * nkv * (hd / 4), 256)), n1(256));
    bar(d);
}

void Pass::attention(Dispatch& d, const Mistral3Layer& L, uint32_t l, State& st, const PassIn& in) {
    const uint32_t nh = h_.n_head, nkv = h_.n_head_kv, hd = h_.head_dim, nq = nh * hd, nb = in.nb;
    const Mat mq = w_.mat(L.attn_q), mk = w_.mat(L.attn_k), mv_w = w_.mat(L.attn_v);
    if (can_fuse_qkv(gemm_, nb, mq, mk)) {
        const bool has_v = mv_w.kernel_type == "Q4K" && mv_w.rows == mk.rows;
        const uint32_t total = mq.rows + mk.rows + (has_v ? mv_w.rows : 0u);
        const M3QkvParams pqkv{mq.rows, mk.rows, mq.k, mq.row_bytes, has_v ? 1u : 0u};
        d.run("m3_mv_qkv_q4k_b" + std::to_string(nb), {mq.w, mk.w, has_v ? mv_w.w : mk.w, xn_, q_, k_, v_}, pqkv,
              n1(ceil_div(total, 16)), n1(128));
        if (!has_v) mv(d, mv_w, xn_, v_, nb);
    } else {
        mv(d, mq, xn_, q_, nb);
        mv(d, mk, xn_, k_, nb);
        mv(d, mv_w, xn_, v_, nb);
    }
    bar(d);
    rope_and_kv(d, l, st, in);
    bar(d);
    if (gemm_) {
        const uint32_t group = nh / nkv, h_tile = group <= 4 ? 4u : 8u, bq = h_tile == 4u ? 16u : 8u;
        const float scale = 1.0f / std::sqrt((float)hd);
        AttnPParams p{nh, nkv, hd, nq, nq, (uint32_t)in.pos, 0, nb, scale};
        const std::string kn =
            (h_tile == 4u ? "attend_prefill_128_g4" : "attend_prefill_128") + std::string(kv_fp16_ ? "_f16" : "");
        Buf kbuf = st.kv_k[l], vbuf = kv8_ ? Buf{} : st.kv_v[l];
        if (kv8_) dequantize_kv8(d, st.kv_k[l], (uint64_t)in.pos + nb), kbuf = kf16_, vbuf = vf16_;
        for (uint32_t t = 0; t < nb;) {
            const uint32_t sl = attn_sizer_.next((uint64_t)in.pos + t, nb - t);
            attend_pos = (uint64_t)in.pos + t, attend_tok = sl;
            part(d, "attend");
            p.t_base = t;
            d.run(kn, {q_, kbuf, vbuf, o_}, p, MTLSizeMake(ceil_div(sl, bq), nkv, ceil_div(group, h_tile)), n1(256));
            t += sl;
        }
        bar(d);
    } else {
        attend_decode(d, l, st, in);
    }
    mv(d, w_.mat(L.attn_output), o_, y_, nb);
    bar(d);
}

void Pass::ffn(Dispatch& d, const Mistral3Layer& L, int nb) {
    const Mat mg = w_.mat(L.ffn_gate), mu = w_.mat(L.ffn_up);
    if (!gemm_ && nb <= 4 && mg.kernel_type == "Q4K" && mu.kernel_type == "Q4K" && mg.rows == mu.rows &&
        mg.k % 256 == 0) {
        const M3SwigluParams ps{mg.rows, mg.k, mg.row_bytes};
        d.run("m3_mv_swiglu_q4k_b" + std::to_string(nb), {mg.w, mu.w, xn_, g_}, ps, n1(ceil_div(mg.rows, 8)), n1(128));
        bar(d);
    } else {
        mv(d, mg, xn_, g_, nb);
        mv(d, mu, xn_, u_, nb);
        bar(d);
        swiglu(d, g_, u_, h_.d_ff * (uint32_t)nb);
        bar(d);
    }
    mv(d, w_.mat(L.ffn_down), g_, y_, nb);
    bar(d);
}

}  // namespace tona::metal::m3
