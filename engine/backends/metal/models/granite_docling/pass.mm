// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/granite_docling/pass.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "backends/metal/kernels/params.h"
#include "backends/metal/switches.h"
#include "base/env.h"
#include "gguf/quant.h"

namespace tona::metal::gd {

namespace {

MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

void check_shapes(const GraniteDoclingHparams& h) {
    if (h.head_dim < 2 || h.head_dim % 2 != 0 || h.head_dim > 256)
        throw std::runtime_error("Metal (granite_docling): head_dim must be even and <= 256");
    if (h.n_head % h.n_head_kv != 0)
        throw std::runtime_error("Metal (granite_docling): Q heads not a multiple of KV heads");
    if (h.n_head / h.n_head_kv > 32)
        throw std::runtime_error("Metal (granite_docling): GQA group exceeds 32 simdgroups");
    if (h.n_rot == 0 || h.n_rot > h.head_dim || h.n_rot % 2 != 0)
        throw std::runtime_error("Metal (granite_docling): invalid RoPE dimension count");
}

bool has_virtual_tokens(const int32_t* tokens, int nb) {
    for (int t = 0; t < nb; ++t) {
        if (backend::is_virtual_token(tokens[t])) return true;
    }
    return false;
}

bool supported_prefill64_group(uint32_t g) { return g == 1 || g == 2 || g == 4 || g == 8; }

}  // namespace

Pass::Pass(Device& dev, Weights& w, const GraniteDoclingModel& m, int64_t max_ctx, int cap)
    : dev_(dev),
      w_(w),
      m_(m),
      h_(m.hp()),
      sc_(gd_scaling_params(h_)),
      max_ctx_(max_ctx),
      cap_(std::max(cap, BMAX)),
      kv_fp16_(env::integer("TONA_METAL_KV_FP16", 1) != 0),
      attn_multi_(attn_multi_from_env()),
      attn_mb_(attn_mb_from_env(4, 4)),
      attn_sizer_(attn_slice_from_env()),
      inv_freq_(gd_build_inv_freq(h_.n_rot, h_.rope_base)) {
    check_shapes(h_);
    mvc_ = {false, mma_from_env(), mma_tokens_from_env(), mv5_from_env(), mvg_split_from_env(), h_.vocab, 1};

    const uint64_t d = h_.d;
    const uint64_t nq = static_cast<uint64_t>(h_.n_head) * h_.head_dim;
    const uint64_t nkv = static_cast<uint64_t>(h_.n_head_kv) * h_.head_dim;
    auto per_token = [&](uint64_t n) { return dev.floats(n * static_cast<uint64_t>(cap_)); };
    R_ = per_token(d);
    xn_ = per_token(d);
    y_ = per_token(d);
    // +16 tail-tile slack rows for 8x8/16x8 simdgroup prefill loads
    q_ = dev.floats(nq * static_cast<uint64_t>(cap_ + 16));
    k_ = per_token(nkv);
    v_ = per_token(nkv);
    o_ = dev.floats(nq * static_cast<uint64_t>(cap_ + 16));
    g_ = per_token(h_.d_ff);
    u_ = per_token(h_.d_ff);
    attn_part_ = dev.floats(static_cast<uint64_t>(BMAX) * h_.n_head * ATTN_GPARTS * (h_.head_dim + 2));
    tok_ = per_token(1);
    cs_ = per_token(h_.n_rot);
    res_scale_ = dev.floats(1);
    res_scale_.f32()[0] = sc_.residual;
}

State Pass::make_state() {
    State s;
    const uint64_t elems = static_cast<uint64_t>(max_ctx_) * h_.n_head_kv * h_.head_dim;
    const uint64_t floats = kv_fp16_ ? ceil_div(elems, 2) : elems;
    s.kv_k.reserve(h_.n_layer);
    s.kv_v.reserve(h_.n_layer);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        s.kv_k.push_back(dev_.floats(floats));
        s.kv_v.push_back(dev_.floats(floats));
    }
    return s;
}

void Pass::write_positions(int64_t pos, int nb, int row0) {
    const uint32_t n_rot = h_.n_rot;
    const uint32_t half = n_rot / 2;
    for (int t = 0; t < nb; ++t) {
        const int64_t p = pos + t;
        float* dst = cs_.f32() + static_cast<size_t>(row0 + t) * n_rot;
        for (uint32_t i = 0; i < half; ++i) {
            const double ang = static_cast<double>(p) * inv_freq_[i];
            dst[i] = static_cast<float>(std::cos(ang));
            dst[half + i] = static_cast<float>(std::sin(ang));
        }
    }
}

void Pass::fill_embeddings(Dispatch& d, const PassIn& in) {
    const uint32_t dim = h_.d;
    if (in.host_emb != nullptr) {
        float* dst = R_.f32();
        const size_t n = static_cast<size_t>(in.nb) * dim;
        for (size_t i = 0; i < n; ++i) dst[i] = in.host_emb[i] * sc_.embedding;
        return;
    }
    if (has_virtual_tokens(in.tokens, in.nb)) {
        const TensorInfo& te = *m_.tok_embd();
        for (int t = 0; t < in.nb; ++t) {
            float* dst = R_.f32() + static_cast<size_t>(t) * dim;
            if (backend::is_virtual_token(in.tokens[t])) {
                const float* row = backend::image_row(in.image_rows, in.tokens[t]);
                for (uint32_t i = 0; i < dim; ++i) dst[i] = row[i] * sc_.embedding;
            } else {
                if (in.tokens[t] < 0 || in.tokens[t] >= static_cast<int32_t>(h_.vocab))
                    throw std::runtime_error("Metal (granite_docling): token outside vocabulary");
                dequantize_rows(te.type, te.data, in.tokens[t], 1, dim, dst);
                for (uint32_t i = 0; i < dim; ++i) dst[i] *= sc_.embedding;
            }
        }
        return;
    }
    for (int t = 0; t < in.nb; ++t) {
        if (in.tokens[t] < 0 || in.tokens[t] >= static_cast<int32_t>(h_.vocab))
            throw std::runtime_error("Metal (granite_docling): token outside vocabulary");
        tok_.i32()[t] = in.tokens[t];
    }
    const Mat te = w_.mat(m_.tok_embd());
    d.run("gather_" + te.kernel_type, {te.w, tok_, R_}, GatherParams{dim, te.row_bytes, 1},
          MTLSizeMake(ceil_div(dim / 8, 64), static_cast<uint64_t>(in.nb), 1), n1(64));
    bar(d);
    if (sc_.embedding != 1.0f) {
        const uint32_t n = static_cast<uint32_t>(in.nb) * dim;
        d.run("gd_scale", {R_}, ScaleParams{n, sc_.embedding}, n1(ceil_div(n, 256)), n1(256));
        bar(d);
    }
}

void Pass::begin(id<MTLComputeCommandEncoder> enc, const PassIn& in) {
    if (in.nb < 1 || in.nb > (in.prefill ? cap_ : BMAX))
        throw std::logic_error("Metal (granite_docling): pass width out of range");
    gemm_ = in.prefill;
    if (in.n_batch > 0) {
        for (int j = 0; j < in.n_batch; ++j) {
            if (in.batch[j].pos + in.batch[j].nb > max_ctx_)
                throw std::runtime_error("Metal (granite_docling): context full");
            write_positions(in.batch[j].pos, in.batch[j].nb, in.batch[j].row0);
        }
    } else {
        if (in.pos + in.nb > max_ctx_) throw std::runtime_error("Metal (granite_docling): context full");
        write_positions(in.pos, in.nb);
    }
    Dispatch d{enc, dev_};
    fill_embeddings(d, in);
    rms_norm(d, R_, m_.layers()[0].attn_norm, xn_, in.nb);
    bar(d);
}

void Pass::layer(id<MTLComputeCommandEncoder> enc, State& st, const PassIn& in, uint32_t l) {
    Dispatch d{enc, dev_};
    const GraniteDoclingLayer& L = m_.layers()[l];
    attention(d, L, l, st, in);
    add_scaled_rms_norm(d, y_, L.ffn_norm, xn_, in.nb);
    ffn(d, L, in.nb);
    const T next = (l + 1 < h_.n_layer) ? m_.layers()[l + 1].attn_norm : m_.output_norm();
    const bool has_ds =
        in.deepstack != nullptr && l < in.deepstack->size() && (*in.deepstack)[l].b != nil && in.img_slot.b != nil;
    if (has_ds) {
        const uint32_t n = static_cast<uint32_t>(in.nb) * h_.d;
        d.run("gd_scaled_add", {R_, y_}, ScaleParams{n, sc_.residual}, n1(ceil_div(n, 256)), n1(256));
        bar(d);
        d.run("gd_deepstack_add", {R_, (*in.deepstack)[l], in.img_slot},
              GdDeepStackParams{static_cast<uint32_t>(in.nb), h_.d}, n1(static_cast<uint64_t>(in.nb)), n1(256));
        bar(d);
        rms_norm(d, R_, next, xn_, in.nb);
        bar(d);
    } else {
        add_scaled_rms_norm(d, y_, next, xn_, in.nb);
    }
}

void Pass::finish(id<MTLComputeCommandEncoder> enc, const PassIn& in) {
    if (!in.logits.b) return;
    Dispatch d{enc, dev_};
    mv(d, w_.mat(m_.output()), xn_, in.logits, in.nb);
    if (sc_.inv_logits != 1.0f) {
        bar(d);
        const uint32_t n = static_cast<uint32_t>(in.nb) * h_.vocab;
        d.run("gd_scale", {in.logits}, ScaleParams{n, sc_.inv_logits}, n1(ceil_div(n, 256)), n1(256));
    }
}

void Pass::head(id<MTLComputeCommandEncoder> enc, int t0, int n, const Buf& logits) {
    Dispatch d{enc, dev_};
    mv(d, w_.mat(m_.output()), xn_.at(static_cast<uint64_t>(t0) * h_.d * 4), logits, n);
    if (sc_.inv_logits != 1.0f) {
        bar(d);
        const uint32_t total = static_cast<uint32_t>(n) * h_.vocab;
        d.run("gd_scale", {logits}, ScaleParams{total, sc_.inv_logits}, n1(ceil_div(total, 256)), n1(256));
    }
}

MvConfig Pass::mv_config() const {
    MvConfig c = mvc_;
    c.gemm = gemm_;
    return c;
}

void Pass::mv(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, int nb) { metal::mv(d, mv_config(), w, x, y, nb); }

void Pass::rms_norm(Dispatch& d, const Buf& x, T w, const Buf& y, int nb) {
    const NormParams p{h_.d, h_.d, h_.d, h_.d, 1u, 1u, h_.rms_eps, 1.0f};
    d.run("rms_rows", {x, y, w_.vec(w)}, p, n1(static_cast<uint64_t>(nb)), n1(256));
}

void Pass::add_scaled_rms_norm(Dispatch& d, const Buf& a, T w, const Buf& y, int nb) {
    const NormParams p{h_.d, h_.d, h_.d, h_.d, 1u, 1u, h_.rms_eps, 1.0f};
    d.run("add_scaled_rms_rows", {R_, a, res_scale_, y, w_.vec(w)}, p, n1(static_cast<uint64_t>(nb)), n1(256));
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
    const uint32_t threads = hd / 2;
    const uint64_t row_elems = static_cast<uint64_t>(nkv) * hd;
    const uint64_t elem_b = kv_fp16_ ? 2 : 4;
    if (in.n_batch == 0) {
        const GdRopeParams p{nh, nkv, hd, n_rot, static_cast<uint32_t>(in.nb)};
        const std::string kn = kv_fp16_ ? "gd_rope_neox_qkv_f16" : "gd_rope_neox_qkv_f32";
        const Buf kc = st.kv_k[l].at(static_cast<uint64_t>(in.pos) * row_elems * elem_b);
        const Buf vc = st.kv_v[l].at(static_cast<uint64_t>(in.pos) * row_elems * elem_b);
        d.run(kn, {q_, k_, v_, cs_, kc, vc}, p, MTLSizeMake(nh + nkv, static_cast<uint64_t>(in.nb), 1), n1(threads));
        return;
    }
    const GdRopeParams pq{nh, nkv, hd, n_rot, static_cast<uint32_t>(in.nb)};
    d.run("gd_rope_neox_q", {q_, cs_}, pq, MTLSizeMake(nh, static_cast<uint64_t>(in.nb), 1), n1(threads));
    const std::string kn = kv_fp16_ ? "gd_rope_neox_kv_f16" : "gd_rope_neox_kv_f32";
    for (int j = 0; j < in.n_batch; ++j) {
        const BatchSlot& b = in.batch[j];
        const GdRopeParams pk{nh, nkv, hd, n_rot, static_cast<uint32_t>(b.nb)};
        const Buf ks = k_.at(static_cast<uint64_t>(b.row0) * row_elems * 4);
        const Buf vs = v_.at(static_cast<uint64_t>(b.row0) * row_elems * 4);
        const Buf cs = cs_.at(static_cast<uint64_t>(b.row0) * n_rot * 4);
        const Buf kc = b.st->kv_k[l].at(static_cast<uint64_t>(b.pos) * row_elems * elem_b);
        const Buf vc = b.st->kv_v[l].at(static_cast<uint64_t>(b.pos) * row_elems * elem_b);
        d.run(kn, {ks, vs, cs, kc, vc}, pk, MTLSizeMake(nkv, static_cast<uint64_t>(b.nb), 1), n1(threads));
    }
}

void Pass::attend_decode_one(Dispatch& d, uint32_t l, const AttnSlice& s) {
    const uint32_t nh = h_.n_head, nkv = h_.n_head_kv, hd = h_.head_dim, nq = nh * hd;
    const AttnGParams p{
        nh, nkv, hd, static_cast<uint32_t>(s.pos + 1), ATTN_GPARTS, static_cast<uint32_t>(s.nb), nq, sc_.attention};
    if (hd == 128) {
        const std::string base = kv_fp16_ ? "attend_gpart_plain_f16" : "attend_gpart_plain";
        if (attn_multi_ && s.nb > 1) {
            const uint64_t p_stride = static_cast<uint64_t>(nh) * ATTN_GPARTS * (hd + 2) * 4;
            for (int t0 = 0, B = 1; t0 < s.nb; t0 += B) {
                const uint32_t n0 = static_cast<uint32_t>(s.pos + t0 + 1), ps = attn_gpart_size(n0);
                B = 1;
                const int lim = std::min(attn_mb_, s.nb - t0);
                while (B < lim && attn_gpart_size(n0 + static_cast<uint32_t>(B)) == ps) ++B;
                const AttnGParams sub{nh, nkv, hd, n0, ATTN_GPARTS, static_cast<uint32_t>(B), nq, sc_.attention};
                const Buf qt = s.q.at(static_cast<uint64_t>(t0) * nq * 4);
                const Buf pt = attn_part_.at(static_cast<uint64_t>(t0) * p_stride);
                const std::string kn = B == 1 ? base : base + "_m" + std::to_string(B);
                d.run(kn, {qt, s.st->kv_k[l], s.st->kv_v[l], pt}, sub, MTLSizeMake(attn_gparts_of(sub), nkv, 1),
                      n1(32ull * (nh / nkv)));
            }
        } else {
            d.run(base, {s.q, s.st->kv_k[l], s.st->kv_v[l], attn_part_}, p,
                  MTLSizeMake(attn_gparts_of(p), nkv, static_cast<uint64_t>(s.nb)), n1(32ull * (nh / nkv)));
        }
        bar(d);
        d.run("attend_gjoin_plain", {s.q, attn_part_, s.o}, p, MTLSizeMake(nh, static_cast<uint64_t>(s.nb), 1),
              n1(256));
        bar(d);
        return;
    }
    if (hd == 64) {
        const std::string kn = kv_fp16_ ? "gd_attend_decode_64_f16" : "gd_attend_decode_64_f32";
        d.run(kn, {s.q, s.st->kv_k[l], s.st->kv_v[l], attn_part_}, p,
              MTLSizeMake(attn_gparts_of(p), nkv, static_cast<uint64_t>(s.nb)), n1(32ull * (nh / nkv)));
        bar(d);
        d.run("attend_gjoin_plain", {s.q, attn_part_, s.o}, p, MTLSizeMake(nh, static_cast<uint64_t>(s.nb), 1),
              n1(256));
        bar(d);
        return;
    }
    const std::string kn = kv_fp16_ ? "gd_attend_decode_generic_f16" : "gd_attend_decode_generic_f32";
    d.run(kn, {s.q, s.st->kv_k[l], s.st->kv_v[l], s.o}, p, MTLSizeMake(nh, static_cast<uint64_t>(s.nb), 1), n1(256));
    bar(d);
}

void Pass::attend_decode(Dispatch& d, uint32_t l, State& st, const PassIn& in) {
    if (in.n_batch == 0) return attend_decode_one(d, l, {&st, in.pos, in.nb, q_, o_});
    const uint64_t nq = static_cast<uint64_t>(h_.n_head) * h_.head_dim;
    for (int j = 0; j < in.n_batch; ++j) {
        const BatchSlot& b = in.batch[j];
        attend_decode_one(d, l,
                          {b.st, b.pos, b.nb, q_.at(static_cast<uint64_t>(b.row0) * nq * 4),
                           o_.at(static_cast<uint64_t>(b.row0) * nq * 4)});
    }
}

void Pass::attend_prefill(Dispatch& d, uint32_t l, State& st, const PassIn& in) {
    const uint32_t nh = h_.n_head, nkv = h_.n_head_kv, hd = h_.head_dim, nq = nh * hd;
    const uint32_t nb = static_cast<uint32_t>(in.nb), group = nh / nkv;
    if (hd == 128) {
        const uint32_t h_tile = group <= 4 ? 4u : 8u;
        const uint32_t bq = h_tile == 4u ? 16u : 8u;
        AttnPParams p{nh, nkv, hd, nq, nq, static_cast<uint32_t>(in.pos), 0, nb, sc_.attention};
        const std::string kn =
            (h_tile == 4u ? "attend_prefill_128_g4" : "attend_prefill_128") + std::string(kv_fp16_ ? "_f16" : "");
        for (uint32_t t = 0; t < nb;) {
            const uint32_t sl = attn_sizer_.next(static_cast<uint64_t>(in.pos) + t, nb - t);
            attend_pos = static_cast<uint64_t>(in.pos) + t;
            attend_tok = sl;
            part(d, "attend");
            p.t_base = t;
            d.run(kn, {q_, st.kv_k[l], st.kv_v[l], o_}, p, MTLSizeMake(ceil_div(sl, bq), nkv, ceil_div(group, h_tile)),
                  n1(256));
            t += sl;
        }
        bar(d);
        return;
    }
    if (hd == 64 && supported_prefill64_group(group)) {
        const uint32_t tt = 8u / group;
        const std::string kn = "gd_attend_prefill_64_g" + std::to_string(group) + (kv_fp16_ ? "_f16" : "_f32");
        for (uint32_t t = 0; t < nb;) {
            const uint32_t sl = attn_sizer_.next(static_cast<uint64_t>(in.pos) + t, nb - t);
            attend_pos = static_cast<uint64_t>(in.pos) + t;
            attend_tok = sl;
            part(d, "attend");
            const AttnPParams p{nh, nkv, hd, nq, nq, static_cast<uint32_t>(in.pos), t, sl, sc_.attention};
            d.run(kn, {q_, st.kv_k[l], st.kv_v[l], o_}, p, n1(ceil_div(sl, tt) * nkv), n1(256));
            t += sl;
        }
        bar(d);
        return;
    }
    const AttnGParams p{nh, nkv, hd, static_cast<uint32_t>(in.pos + 1), ATTN_GPARTS, nb, nq, sc_.attention};
    const std::string kn = kv_fp16_ ? "gd_attend_decode_generic_f16" : "gd_attend_decode_generic_f32";
    d.run(kn, {q_, st.kv_k[l], st.kv_v[l], o_}, p, MTLSizeMake(nh, nb, 1), n1(256));
    bar(d);
}

void Pass::attention(Dispatch& d, const GraniteDoclingLayer& L, uint32_t l, State& st, const PassIn& in) {
    mv(d, w_.mat(L.attn_q), xn_, q_, in.nb);
    mv(d, w_.mat(L.attn_k), xn_, k_, in.nb);
    mv(d, w_.mat(L.attn_v), xn_, v_, in.nb);
    bar(d);
    rope_and_kv(d, l, st, in);
    bar(d);
    if (gemm_)
        attend_prefill(d, l, st, in);
    else
        attend_decode(d, l, st, in);
    mv(d, w_.mat(L.attn_output), o_, y_, in.nb);
    bar(d);
}

void Pass::ffn(Dispatch& d, const GraniteDoclingLayer& L, int nb) {
    mv(d, w_.mat(L.ffn_gate), xn_, g_, nb);
    mv(d, w_.mat(L.ffn_up), xn_, u_, nb);
    bar(d);
    swiglu(d, g_, u_, h_.d_ff * static_cast<uint32_t>(nb));
    bar(d);
    mv(d, w_.mat(L.ffn_down), g_, y_, nb);
    bar(d);
}

}  // namespace tona::metal::gd
