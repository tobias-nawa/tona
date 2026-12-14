// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/qwen35moe/pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "backends/metal/guards.h"
#include "backends/metal/host_math.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/switches.h"

namespace tona::metal::q35 {

namespace {

MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

void check_shapes(const Qwen35Hparams& h) {
    if (h.dn_head_dim != 128) throw std::runtime_error("Metal: DeltaNet head dim must be 128");
    if (h.n_expert > 1024) throw std::runtime_error("Metal: more than 1024 experts");
    // attend_t (kernels/qsa_prefill.metal) holds head dim 256; attend_dpart reads float4 rows of whole simdgroups
    if (h.head_dim != 256) throw std::runtime_error("Metal: qwen35moe attention needs head dim 256");
    if (h.n_head % h.n_head_kv) throw std::runtime_error("Metal: Q heads not a multiple of the KV heads");
}

// Dense causal attention through attend_t: blocks of 8 cells, every block selected (one bitmap row for all tokens)
constexpr uint32_t DENSE_BLOCK = 8;

}  // namespace

Pass::Pass(Device& dev, Weights& w, const Qwen35MoeModel& m, int64_t max_ctx, int cap, bool mtp)
    : dev_(dev), w_(w), m_(m), h_(m.hp()), max_ctx_(max_ctx), cap_(std::max(cap, BMAX)) {
    const Qwen35Hparams& h = h_;
    check_shapes(h);
    const DeltaNetDims D = h.deltanet();
    const uint64_t d = h.d, vd = D.v_dim(), ch = 2 * D.k_dim() + vd, nq = (uint64_t)h.n_head * h.head_dim;
    const uint64_t used = h.n_expert_used;
    mvc_ = {false,   mma_from_env(), mma_tokens_from_env(), mv5_from_env(), mvg_split_from_env(),
            h.vocab, h.n_expert_used};
    auto per_token = [&](uint64_t n) { return dev.floats(n * cap_); };
    auto per_tile = [&](uint64_t n) { return dev.floats(n * (uint64_t)(cap_ + 16)); };  // +16 tail-tile slack
    R_ = per_token(d), xn_ = per_token(d), y_ = per_token(d);
    qkv_ = per_token(ch), z_ = per_token(vd), alpha_ = per_token(h.dn_v_heads), beta_ = per_token(h.dn_v_heads);
    conv_ = per_token(ch), o_ = per_tile(std::max(vd, nq)), qfull_ = per_tile(2 * nq);
    moe_group_fast_ = moe_group_fast_from_env(), kv_fp16_ = kv_fp16_from_env();
    const uint64_t kv_rows = kv_fp16_ ? (uint64_t)cap_ : (uint64_t)BMAX;
    k_tmp_ = dev.floats(kv_rows * h.n_head_kv * h.head_dim);
    v_tmp_ = dev.floats(kv_rows * h.n_head_kv * h.head_dim);
    rlogits_ = per_token(h.n_expert), ids_ = per_token(used), ew_ = per_token(used);
    g_ = per_token(used * h.expert_ff), u_ = per_token(used * h.expert_ff), eout_ = per_token(used * d);
    sg_ = per_token(h.shexp_ff), su_ = per_token(h.shexp_ff), so_ = per_token(d), gd_ = per_token(1);
    tok_ = per_token(1), cs_pos_ = per_token(h.rope_dims), nan_ = dev.floats(1);
    goff_ = dev.floats(h.n_expert + 1), perm_ = per_token(used), glist_ = per_token(used);
    attn_group_ = attn_group_from_env();
    attn_multi_ = attn_multi_from_env();
    attn_lazy_ = attn_lazy_from_env();
    attn_mb_ = attn_mb_from_env(2, 2);
    fuse_add_ = fuse_add_from_env();
    prefill_tiled_ = prefill_tiled_from_env();
    attn_sizer_ = AttnSliceSizer(attn_slice_from_env());
    parts_cap_ = (uint32_t)ceil_div(max_ctx, ATTN_PART);
    // The old kernel's parts of one token, or ATTN_GPARTS per token of a pass for attend_gpart
    attn_part_ = dev.floats((uint64_t)h.n_head * std::max<uint64_t>(parts_cap_, (uint64_t)BMAX * ATTN_GPARTS) *
                            (h.head_dim + 2));
    bits_ = dev.floats(max_ctx / DENSE_BLOCK / 32 + 2);
    std::memset(bits_.b.contents, 0xff, bits_.b.length);
    int n_dn = 0, n_attn = 0;
    for (uint32_t l = 0; l < h.n_layer; l++) slot_of_layer_.push_back(h.is_attn(l) ? n_attn++ : n_dn++);
    if (!mtp) return;
    mtp_kv_ = n_attn;
    mb_.e = per_token(d), mb_.hin = per_token(d), mb_.x = per_token(2 * d), mb_.R = per_token(d);
}

State Pass::make_state() {
    const Qwen35Hparams& h = h_;
    const DeltaNetDims D = h.deltanet();
    const uint64_t ch = 2 * D.k_dim() + D.v_dim(), nkv = (uint64_t)h.n_head_kv * h.head_dim;
    const uint64_t kv_elems = kv_fp16_ ? ((max_ctx_ + 8) * nkv + 1) / 2 : (max_ctx_ + 8) * nkv;
    State s;
    for (uint32_t l = 0; l < h.n_layer; l++) {
        if (h.is_attn(l)) {
            // Slack for the prefill tiles: attend_t reads K and V in windows of 8 cells (seq.mm)
            s.kv_k.push_back(dev_.floats(kv_elems));
            s.kv_v.push_back(dev_.floats(kv_elems));
            continue;
        }
        for (Recurrent* r : {&s.live, &s.backup, &s.saved}) {
            r->state.push_back(dev_.floats((uint64_t)h.dn_v_heads * 128 * 128));
            r->win.push_back(dev_.floats((uint64_t)(h.dn_conv - 1) * ch));
        }
        s.keep_qkv.push_back(dev_.floats((uint64_t)BMAX * ch));
        s.keep_alpha.push_back(dev_.floats((uint64_t)BMAX * h.dn_v_heads));
        s.keep_beta.push_back(dev_.floats((uint64_t)BMAX * h.dn_v_heads));
    }
    if (mtp_kv_ >= 0) {
        s.kv_k.push_back(dev_.floats(kv_elems));
        s.kv_v.push_back(dev_.floats(kv_elems));
    }
    return s;
}

void Pass::write_positions(int64_t pos, int nb, int row0) {
    for (int t = 0; t < nb; t++) {
        const auto cs = rope_table(h_.rope_dims, pos + t, h_.rope_base);
        std::copy(cs.begin(), cs.end(), cs_pos_.f32() + (size_t)(row0 + t) * h_.rope_dims);
    }
}

void Pass::begin(id<MTLComputeCommandEncoder> enc, const PassIn& in) {
    if (in.nb < 1 || in.nb > (in.prefill ? cap_ : BMAX)) throw std::logic_error("Metal: pass width out of range");
    validate_tokens(in.tokens, in.nb, h_.vocab);
    gemm_ = in.prefill, pending_add_ = false;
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
    nan_.i32()[0] = 0;
    Dispatch d{enc, dev_};
    const Mat te = w_.mat(m_.tok_embd());
    d.run("gather_" + te.kernel_type, {te.w, tok_, R_}, GatherParams{h_.d, te.row_bytes, 1},
          MTLSizeMake(ceil_div(h_.d / 8, 64), in.nb, 1), MTLSizeMake(64, 1, 1));
    bar(d);
}

void Pass::layer(id<MTLComputeCommandEncoder> enc, State& st, const PassIn& in, uint32_t l) {
    Dispatch d{enc, dev_};
    const Qwen35Layer& L = m_.layers()[l];
    norm_with_add(d, L.attn_norm, xn_, in.nb);
    bar(d);
    if (h_.is_attn(l))
        attention(d, L, slot_of_layer_[l], st, in);
    else
        deltanet(d, L, slot_of_layer_[l], st, in);
    if (fuse_add_) {
        add_rms(d, L.post_attn_norm, xn_, in.nb);
        bar(d);
    } else {
        add(d, in.nb);
        bar(d);
        norm(d, L.post_attn_norm, xn_, in.nb);
        bar(d);
    }
    moe(d, L.moe, in.nb);
    if (fuse_add_)
        pending_add_ = true;
    else
        add(d, in.nb), bar(d);
}

// The final norm always runs, so that head() can read it after a prefill without logits
void Pass::finish(id<MTLComputeCommandEncoder> enc, const PassIn& in) {
    Dispatch d{enc, dev_};
    norm_with_add(d, m_.output_norm(), xn_, in.nb);
    if (in.logits.b) {
        bar(d);
        mv(d, w_.mat(m_.output()), xn_, in.logits, in.nb);
    }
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

void Pass::mv(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, int nb) { metal::mv(d, mv_config(), w, x, y, nb); }

void Pass::norm(Dispatch& d, T w, const Buf& out, int nb) {
    const uint32_t n = h_.d;
    d.run("rms_rows", {R_, out, w_.vec(w)}, NormParams{n, n, n, n, 1, 1, h_.rms_eps, 1.0f}, n1(nb), n1(256));
}

void Pass::add_rms(Dispatch& d, T w, const Buf& out, int nb) {
    const uint32_t n = h_.d;
    d.run("add_rms_rows", {R_, y_, out, w_.vec(w)}, NormParams{n, n, n, n, 1, 1, h_.rms_eps, 1.0f}, n1(nb), n1(256));
}

void Pass::norm_with_add(Dispatch& d, T w, const Buf& out, int nb) {
    const bool fused = pending_add_;
    pending_add_ = false;
    if (fused)
        add_rms(d, w, out, nb);
    else
        norm(d, w, out, nb);
}

void Pass::add(Dispatch& d, int nb) {
    const uint32_t n = h_.d * nb;
    if (n % 4 == 0) {
        const uint32_t n4 = n / 4;
        d.run("add_rows_v4", {R_, y_}, n4, n1(ceil_div(n4, 256)), n1(256));
    } else {
        d.run("add_rows", {R_, y_}, n, n1(ceil_div(n, 256)), n1(256));
    }
}

void Pass::swiglu(Dispatch& d, const Buf& g, const Buf& u, uint32_t n) {
    if (n % 4 == 0 && g.off % 16 == 0 && u.off % 16 == 0) {
        const uint32_t n4 = n / 4;
        d.run("swiglu_v4", {g, u}, n4, n1(ceil_div(n4, 256)), n1(256));
    } else {
        d.run("swiglu", {g, u}, n, n1(ceil_div(n, 256)), n1(256));
    }
}

void Pass::copy_f32(Dispatch& d, const Buf& src, const Buf& dst, uint32_t n) {
    if (n % 4 == 0 && src.off % 16 == 0 && dst.off % 16 == 0) {
        const uint32_t n4 = n / 4;
        d.run("copy_f32_v4", {src, dst}, n4, n1(ceil_div(n4, 256)), n1(256));
    } else {
        d.run("copy_f32", {src, dst}, n, n1(ceil_div(n, 256)), n1(256));
    }
}

// A decode pass keeps the recurrence's inputs per layer (st.keep_*), so commit(m < nb) can replay it (replay_dn)
void Pass::deltanet(Dispatch& d, const Qwen35Layer& L, int i, State& st, const PassIn& in) {
    const DeltaNetDims D = h_.deltanet();
    const uint32_t nv = h_.dn_v_heads, vd = (uint32_t)D.v_dim(), ch = (uint32_t)(2 * D.k_dim() + vd);
    const int nb = in.nb;
    const bool keep = !gemm_ && nb <= BMAX && in.n_batch == 0;
    const DnIn dn{keep ? st.keep_qkv[i] : qkv_, keep ? st.keep_alpha[i] : alpha_, keep ? st.keep_beta[i] : beta_, nb,
                  o_};
    const DnParams p{ch, h_.dn_conv, h_.dn_k_heads, nv, (uint32_t)nb, h_.rms_eps};
    mv(d, w_.mat(L.dn.qkv), xn_, dn.qkv, nb);
    mv(d, w_.mat(L.dn.gate), xn_, z_, nb);
    mv(d, w_.mat(L.dn.beta), xn_, dn.beta, nb);
    mv(d, w_.mat(L.dn.alpha), xn_, dn.alpha, nb);
    bar(d);
    if (in.n_batch == 0) {
        dn_recur(d, L.dn, i, st.live, in.split_backup ? st.backup : st.live, dn);
    } else {
        for (int j = 0; j < in.n_batch; j++) {
            if (j > 0) bar(d);
            const BatchSlot& b = in.batch[j];
            const Buf sq = qkv_.at((uint64_t)b.row0 * ch * 4), sa = alpha_.at((uint64_t)b.row0 * nv * 4);
            const Buf sb = beta_.at((uint64_t)b.row0 * nv * 4);
            if (b.nb > 1) {
                copy_f32(d, sq, b.st->keep_qkv[i], (uint32_t)b.nb * ch);
                copy_f32(d, sa, b.st->keep_alpha[i], (uint32_t)b.nb * nv);
                copy_f32(d, sb, b.st->keep_beta[i], (uint32_t)b.nb * nv);
            }
            Recurrent& dst = (in.split_backup && b.nb > 1) ? b.st->backup : b.st->live;
            dn_recur(d, L.dn, i, b.st->live, dst, {sq, sa, sb, b.nb, o_.at((uint64_t)b.row0 * vd * 4)});
        }
    }
    bar(d);
    d.run("dn_out_silu", {o_, z_, w_.vec(L.dn.ssm_norm)}, p, n1(ceil_div((uint64_t)nv * nb, 4)), n1(128));
    bar(d);
    mv(d, w_.mat(L.dn.ssm_out), o_, y_, nb);
    bar(d);
}

void Pass::dn_recur(Dispatch& d, const DeltaNetWeights& w, int i, const Recurrent& r_in, Recurrent& r_out,
                    const DnIn& in) {
    const DeltaNetDims D = h_.deltanet();
    const uint32_t nv = h_.dn_v_heads;
    const DnParams p{(uint32_t)(2 * D.k_dim() + D.v_dim()), h_.dn_conv, h_.dn_k_heads, nv, (uint32_t)in.nb, h_.rms_eps};
    if (in.nb > 32) {
        d.run("dn_conv_prefill", {in.qkv, r_in.win[i], w_.vec(w.conv1d), conv_}, p,
              MTLSizeMake(ceil_div(p.ch, 256), ceil_div(p.nb, 32), 1), n1(256));
        bar(d);
        d.run("dn_conv_win", {in.qkv, r_in.win[i], r_out.win[i]}, p, n1(ceil_div(p.ch, 256)), n1(256));
    } else {
        d.run("dn_conv", {in.qkv, r_in.win[i], r_out.win[i], w_.vec(w.conv1d), conv_}, p, n1(ceil_div(p.ch, 256)),
              n1(256));
    }
    bar(d);
    d.run("dn_l2", {conv_}, p, n1(ceil_div(2ull * h_.dn_k_heads * in.nb, 4)), n1(128));
    bar(d);
    if (env::integer("TONA_METAL_DN_SUB8", 1) != 0)
        d.run(in.nb <= 8 ? "dn_step_sub8_dec" : "dn_step_sub8",
              {r_in.state[i], r_out.state[i], conv_, in.alpha, in.beta, w_.vec(w.dt_bias), w_.vec(w.a), in.out}, p,
              MTLSizeMake(8, nv, 1), n1(128));
    else
        d.run("dn_step",
              {r_in.state[i], r_out.state[i], conv_, in.alpha, in.beta, w_.vec(w.dt_bias), w_.vec(w.a), in.out}, p,
              MTLSizeMake(2, nv, 1), n1(256));
}

void Pass::replay_dn(id<MTLComputeCommandEncoder> enc, State& st, int m) {
    Dispatch d{enc, dev_};
    gemm_ = false;
    for (uint32_t l = 0; l < h_.n_layer; l++) {
        if (h_.is_attn(l)) continue;
        const int i = slot_of_layer_[l];
        dn_recur(d, m_.layers()[l].dn, i, st.live, st.live,
                 DnIn{st.keep_qkv[i], st.keep_alpha[i], st.keep_beta[i], m, o_});
    }
}

// K and V of the nb tokens join the cache first, then Q with its gate attends over every position up to its own
void Pass::attention(Dispatch& d, const Qwen35Layer& L, int i, State& st, const PassIn& in) {
    const GatedAttentionWeights& w = L.attn;
    const uint32_t hd = h_.head_dim, nq = h_.n_head * hd, nb = in.nb;
    mv(d, w_.mat(w.q), xn_, qfull_, nb);
    attention_kv(d, w, i, st, in);
    d.run("norm_rope", {qfull_, w_.vec(w.q_norm), cs_pos_},
          NormRopeParams{hd, 2 * hd, h_.rope_dims, h_.n_head, 2 * nq, h_.rms_eps}, n1((uint64_t)h_.n_head * nb),
          n1(256));
    bar(d);
    if (gemm_)
        attend_prefill(d, i, st, in);
    else
        attend_decode(d, i, st, in);
    bar(d);
    mv(d, w_.mat(w.o), o_, y_, nb);
    bar(d);
}

void Pass::attention_kv(Dispatch& d, const GatedAttentionWeights& w, int i, State& st, const PassIn& in) {
    const uint32_t hd = h_.head_dim, nkv = h_.n_head_kv, row = nkv * hd, nb = in.nb;
    if (kv_fp16_) {
        mv(d, w_.mat(w.k), xn_, k_tmp_, nb);
        mv(d, w_.mat(w.v), xn_, v_tmp_, nb);
        bar(d);
        d.run("norm_rope", {k_tmp_, w_.vec(w.k_norm), cs_pos_},
              NormRopeParams{hd, hd, h_.rope_dims, nkv, row, h_.rms_eps}, n1((uint64_t)nkv * nb), n1(256));
        auto pack_v = [&](State& dst, int64_t pos, int row0, int cnt) {
            const uint32_t n4 = ((uint32_t)cnt * row) / 4;
            d.run("f32_to_f16_v4", {v_tmp_.at((uint64_t)row0 * row * 4), dst.kv_v[i].at((uint64_t)pos * row * 2)}, n4,
                  n1(ceil_div(n4, 256)), n1(256));
        };
        auto pack_k = [&](State& dst, int64_t pos, int row0, int cnt) {
            const uint32_t n4 = ((uint32_t)cnt * row) / 4;
            d.run("f32_to_f16_v4", {k_tmp_.at((uint64_t)row0 * row * 4), dst.kv_k[i].at((uint64_t)pos * row * 2)}, n4,
                  n1(ceil_div(n4, 256)), n1(256));
        };
        if (in.n_batch == 0) {
            pack_v(st, in.pos, 0, nb);
            bar(d);
            pack_k(st, in.pos, 0, nb);
            return;
        }
        for (int j = 0; j < in.n_batch; j++) pack_v(*in.batch[j].st, in.batch[j].pos, in.batch[j].row0, in.batch[j].nb);
        bar(d);
        for (int j = 0; j < in.n_batch; j++) pack_k(*in.batch[j].st, in.batch[j].pos, in.batch[j].row0, in.batch[j].nb);
        return;
    }
    if (in.n_batch == 0) {
        const uint64_t at = (uint64_t)in.pos * row * 4;
        mv(d, w_.mat(w.k), xn_, st.kv_k[i].at(at), nb);
        mv(d, w_.mat(w.v), xn_, st.kv_v[i].at(at), nb);
        bar(d);
        d.run("norm_rope", {st.kv_k[i].at(at), w_.vec(w.k_norm), cs_pos_},
              NormRopeParams{hd, hd, h_.rope_dims, nkv, row, h_.rms_eps}, n1((uint64_t)nkv * nb), n1(256));
        return;
    }
    mv(d, w_.mat(w.k), xn_, k_tmp_, nb);
    mv(d, w_.mat(w.v), xn_, v_tmp_, nb);
    bar(d);
    d.run("norm_rope", {k_tmp_, w_.vec(w.k_norm), cs_pos_}, NormRopeParams{hd, hd, h_.rope_dims, nkv, row, h_.rms_eps},
          n1((uint64_t)nkv * nb), n1(256));
    for (int j = 0; j < in.n_batch; j++) {
        const BatchSlot& b = in.batch[j];
        copy_f32(d, v_tmp_.at((uint64_t)b.row0 * row * 4), b.st->kv_v[i].at((uint64_t)b.pos * row * 4),
                 (uint32_t)b.nb * row);
    }
    bar(d);
    for (int j = 0; j < in.n_batch; j++) {
        const BatchSlot& b = in.batch[j];
        copy_f32(d, k_tmp_.at((uint64_t)b.row0 * row * 4), b.st->kv_k[i].at((uint64_t)b.pos * row * 4),
                 (uint32_t)b.nb * row);
    }
}

void Pass::attend_decode_one(Dispatch& d, int i, const AttnSlice& s) {
    const uint32_t hd = h_.head_dim, nq = h_.n_head * hd;
    const float scale = 1.0f / std::sqrt((float)hd);
    if (attn_group_ || kv_fp16_) {  // all tokens and Q heads of a KV head per part (kernels/attend_group.metal)
        const AttnGParams p{h_.n_head,   h_.n_head_kv,   hd,     (uint32_t)(s.pos + 1),
                            ATTN_GPARTS, (uint32_t)s.nb, 2 * nq, scale};
        const std::string base =
            std::string(kv_fp16_ ? "attend_gpart_f16" : "attend_gpart") + (attn_lazy_ ? "" : "_legacy");
        if (attn_multi_ && s.nb > 1) {
            const uint64_t p_stride = (uint64_t)h_.n_head * ATTN_GPARTS * (hd + 2) * 4;
            for (int t0 = 0, B = 1; t0 < s.nb; t0 += B) {
                const uint32_t n0 = (uint32_t)(s.pos + t0 + 1), ps = attn_gpart_size(n0);
                B = 1;
                const int lim = std::min(attn_mb_, s.nb - t0);
                while (B < lim && attn_gpart_size(n0 + (uint32_t)B) == ps) B++;
                const AttnGParams sub{h_.n_head, h_.n_head_kv, hd, n0, ATTN_GPARTS, (uint32_t)B, 2 * nq, scale};
                const Buf qt = s.q.at((uint64_t)t0 * 2 * nq * 4), pt = attn_part_.at((uint64_t)t0 * p_stride);
                const std::string kn = B == 1 ? base : base + "_m" + std::to_string(B);
                d.run(kn, {qt, s.st->kv_k[i], s.st->kv_v[i], pt}, sub,
                      MTLSizeMake(attn_gparts_of(sub), h_.n_head_kv, 1), n1(32ull * (h_.n_head / h_.n_head_kv)));
            }
        } else {
            d.run(base, {s.q, s.st->kv_k[i], s.st->kv_v[i], attn_part_}, p,
                  MTLSizeMake(attn_gparts_of(p), h_.n_head_kv, s.nb), n1(32ull * (h_.n_head / h_.n_head_kv)));
        }
        bar(d);
        d.run("attend_gjoin", {s.q, attn_part_, s.out}, p, MTLSizeMake(h_.n_head, s.nb, 1), n1(256));
        return;
    }
    for (int t = 0; t < s.nb; t++) {
        if (t > 0) bar(d);
        const AttnDParams p{h_.n_head, h_.n_head_kv, hd, (uint32_t)(s.pos + t + 1), parts_cap_, scale};
        const Buf qt = s.q.at((uint64_t)t * 2 * nq * 4);
        d.run("attend_dpart", {qt, s.st->kv_k[i], s.st->kv_v[i], attn_part_}, p,
              MTLSizeMake(ceil_div(p.ncells, ATTN_PART), h_.n_head, 1), n1(256));
        bar(d);
        d.run("attend_djoin", {qt, attn_part_, s.out.at((uint64_t)t * nq * 4)}, p, n1(h_.n_head), n1(256));
    }
}

void Pass::attend_decode(Dispatch& d, int i, State& st, const PassIn& in) {
    if (in.n_batch == 0) return attend_decode_one(d, i, {&st, in.pos, in.nb, qfull_, o_});
    const uint64_t nq = (uint64_t)h_.n_head * h_.head_dim;
    for (int j = 0; j < in.n_batch; j++) {
        if (j > 0) bar(d);
        const BatchSlot& b = in.batch[j];
        attend_decode_one(
            d, i, {b.st, b.pos, b.nb, qfull_.at((uint64_t)b.row0 * 2 * nq * 4), o_.at((uint64_t)b.row0 * nq * 4)});
    }
}

void Pass::attend_prefill(Dispatch& d, int i, State& st, const PassIn& in) {
    const uint32_t hd = h_.head_dim, nq = h_.n_head * hd, group = h_.n_head / h_.n_head_kv;
    if (prefill_tiled_ || kv_fp16_) {
        AttnPParams p{
            h_.n_head, h_.n_head_kv, hd, 2 * nq, nq, (uint32_t)in.pos, 0, (uint32_t)in.nb, 1.0f / std::sqrt((float)hd)};
        const std::string kn = kv_fp16_ ? "attend_prefill_256_g_f16" : "attend_prefill_256_g";
        for (uint32_t t = 0; t < (uint32_t)in.nb;) {
            const uint32_t sl = attn_sizer_.next((uint64_t)in.pos + t, (uint32_t)in.nb - t);
            attend_pos = (uint64_t)in.pos + t, attend_tok = sl, part(d, "attend");
            p.t_base = t;
            d.run(kn, {qfull_, st.kv_k[i], st.kv_v[i], o_}, p,
                  MTLSizeMake(ceil_div(sl, 8), h_.n_head_kv, ceil_div(group, 8)), n1(512));
            t += sl;
        }
        return;
    }
    const float inv = 1.0f / std::sqrt((float)hd);
    AttnTParams p{h_.n_head, h_.n_head_kv, hd, 2 * nq, nq, DENSE_BLOCK, (uint32_t)in.pos, (uint32_t)in.nb, 0, 0, inv};
    for (uint32_t t = 0; t < (uint32_t)in.nb;) {
        const uint32_t sl = attn_sizer_.next((uint64_t)in.pos + t, (uint32_t)in.nb - t);
        attend_pos = (uint64_t)in.pos + t, attend_tok = sl, part(d, "attend");
        p.t_base = t;
        d.run("attend_t", {qfull_, st.kv_k[i], st.kv_v[i], bits_, o_}, p,
              MTLSizeMake(ceil_div(sl, 8), h_.n_head_kv, group), n1(128));
        t += sl;
    }
}

void Pass::moe(Dispatch& d, const MoeWeights& w, int nb) {
    const Mat router = w_.mat(w.router);
    const uint32_t used = h_.n_expert_used, slots = used * nb, n_expert = router.rows;
    mv(d, router, xn_, rlogits_, nb);
    mv(d, w_.mat(w.shexp_gate), xn_, sg_, nb);
    mv(d, w_.mat(w.shexp_up), xn_, su_, nb);
    mv(d, w_.mat(w.shexp_gate_inp), xn_, gd_, nb);
    bar(d);
    d.run("route", {rlogits_, ids_, ew_, nan_}, RouteParams{n_expert, used}, n1(nb), n1(1024));
    swiglu(d, sg_, su_, h_.shexp_ff * nb);
    bar(d);
    part(d, "experts");
    const bool grouped = gemm_ || nb > 1;  // a single token has one slot per expert
    const uint32_t gsplit = gemm_ ? gemm_moe_split(slots, n_expert) : 0u;
    if (grouped) {
        d.run(moe_group_fast_ ? "moe_group_fast" : "moe_group", {ids_, goff_, perm_, glist_},
              GroupParams{n_expert, slots, gemm_ ? gsplit : mvc_.mvg_split}, n1(1), n1(1024));
        bar(d);
    }
    const Groups g{goff_, perm_, glist_};
    MvConfig c = mv_config();
    c.gemm_split = gsplit;
    const Slots sl_in{slots, ids_, h_.d, used, grouped, {}};
    const bool fused = mv_experts_swiglu(d, c, {w_.mat(w.gate_exps), w_.mat(w.up_exps)}, xn_, g_, {sl_in, g});
    if (!fused) mv_experts(d, c, w_.mat(w.gate_exps), xn_, g_, {sl_in, g});
    if (!fused) mv_experts(d, c, w_.mat(w.up_exps), xn_, u_, {sl_in, g});
    mv(d, w_.mat(w.shexp_down), sg_, so_, nb);
    bar(d);
    if (!fused) {
        swiglu(d, g_, u_, slots * h_.expert_ff);
        bar(d);
    }
    mv_experts(d, c, w_.mat(w.down_exps), g_, eout_, {{slots, ids_, h_.expert_ff, 1, grouped, {}}, g});
    bar(d);
    d.run("moe_sum", {eout_, ew_, so_, gd_, y_}, SumParams{h_.d, used, (uint32_t)nb},
          n1(ceil_div((uint64_t)h_.d * nb, 256)), n1(256));
    bar(d);
}

}  // namespace tona::metal::q35
