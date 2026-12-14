// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/kolibri1/pass.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "backends/metal/guards.h"
#include "backends/metal/host_math.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/switches.h"

namespace tona::metal::kol {

namespace {

MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

void check_shapes(const Kolibri1Hparams& h) {
    if (h.head_dim != 128) throw std::runtime_error("Metal: kolibri1 attention needs head dim 128");
    if (h.n_expert > 1024) throw std::runtime_error("Metal: kolibri1 supports at most 1024 experts");
    if (h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0)
        throw std::runtime_error("Metal: Q heads not a multiple of KV heads");
    if (h.n_head / h.n_head_kv > 16) throw std::runtime_error("Metal: kolibri1 GQA group exceeds 16 rows");
}

}  // namespace

Pass::Pass(Device& dev, Weights& w, const Kolibri1Model& m, int64_t max_ctx, int cap)
    : dev_(dev), w_(w), m_(m), h_(m.hp()), max_ctx_(max_ctx), cap_(std::max(cap, BMAX)) {
    const Kolibri1Hparams& h = h_;
    check_shapes(h);
    rcap_ = h.window + (uint32_t)BMAX;
    raw_cap_ = h.pool_block + (uint32_t)BMAX;
    max_blk_ = (uint32_t)((max_ctx_ + h.pool_block - 1) / h.pool_block) + 1u;
    max_cells_ = (uint32_t)std::min<int64_t>(
        max_ctx_, (int64_t)h.index_topk + Kolibri1Hparams::N_SINK + Kolibri1Hparams::N_RECENT);
    n_route_ = std::min<uint32_t>(h.n_head / h.n_head_kv, KOLIBRI_ROUTE_MAX);
    mvc_ = {false,   mma_from_env(), mma_tokens_from_env(), mv5_from_env(), mvg_split_from_env(),
            h.vocab, h.n_expert_used};
    moe_group_fast_ = moe_group_fast_from_env();

    const uint64_t d = h.d, nq = (uint64_t)h.n_head * h.head_dim, nkv = (uint64_t)h.n_head_kv * h.head_dim;
    const uint64_t used = h.n_expert_used;
    auto per_token = [&](uint64_t n) { return dev.floats(n * (uint64_t)cap_); };
    R_ = per_token(d), xn_ = per_token(d), y_ = per_token(d);
    q_ = dev.floats(nq * (uint64_t)(cap_ + 8)), k_ = per_token(nkv), v_ = per_token(nkv), o_ = per_token(nq);
    dg_ = per_token(h.dense_ff), du_ = per_token(h.dense_ff);
    rlogits_ = per_token(h.n_expert), ids_ = per_token(used), ew_ = per_token(used);
    g_ = per_token(used * h.expert_ff), u_ = per_token(used * h.expert_ff), eout_ = per_token(used * d);
    sg_ = per_token(h.shexp_ff), su_ = per_token(h.shexp_ff), so_ = per_token(d);
    tok_ = per_token(1), cs_pos_ = per_token(h.head_dim), nan_ = dev.floats(1);
    goff_ = dev.floats(h.n_expert + 1), perm_ = per_token(used), glist_ = per_token(used);

    // Sparse indexer scratch and split-K decode attention scratch
    q_route_ = dev.floats(ceil_div((uint64_t)cap_ * n_route_ * KOLIBRI_NVFP4_HEAD_BYTES, 4));
    pool_mask_ = dev.floats(ceil_div((uint64_t)cap_ * max_blk_, 4));
    score_batch_ =
        kolibri_score_batch((uint64_t)max_ctx_, (uint32_t)cap_, (uint64_t)[dev.dev() recommendedMaxWorkingSetSize]);
    scores_ = dev.floats((uint64_t)score_batch_ * (uint64_t)max_ctx_);
    cells_ = dev.floats((uint64_t)cap_ * max_cells_);
    n_cells_ = dev.floats((uint64_t)cap_);
    slide_parts_ = (uint32_t)std::max<uint64_t>(1, ceil_div(h.window, 64));
    sparse_parts_ = (uint32_t)std::max<uint64_t>(1, ceil_div(max_cells_, 256));
    const uint32_t max_parts = std::max(slide_parts_, sparse_parts_);
    attn_part_ = dev.floats((uint64_t)BMAX * h.n_head * max_parts * 130u);

    slide_slot_.assign(h.n_layer, -1);
    sparse_slot_.assign(h.n_layer, -1);
    int n_slide = 0, n_sparse_own = 0;
    for (uint32_t l = 0; l < h.n_layer; l++) {
        if (h.is_window[l]) {
            slide_slot_[l] = n_slide++;
        } else if (h.owns_kv(l)) {
            sparse_slot_[l] = n_sparse_own++;
        } else {
            sparse_slot_[l] = sparse_slot_[h.kv_source[l]];
        }
    }
}

State Pass::make_state() {
    const Kolibri1Hparams& h = h_;
    State s;
    const uint64_t ring_floats = (uint64_t)rcap_ * h.n_head_kv * h.head_dim;  // 2 * nkv * hd halfs == nkv * hd floats
    const uint64_t raw_floats = (uint64_t)raw_cap_ * h.head_dim;
    const uint64_t kv_floats = ceil_div((uint64_t)max_ctx_ * 2u * h.n_head_kv * KOLIBRI_NVFP4_HEAD_BYTES, 4);
    const uint64_t blk_floats = ceil_div((uint64_t)max_blk_ * KOLIBRI_NVFP4_HEAD_BYTES, 4);
    for (uint32_t l = 0; l < h.n_layer; l++) {
        if (h.is_window[l]) {
            s.live.slide_ring.push_back(dev_.floats(ring_floats));
            s.saved.slide_ring.push_back(dev_.floats(ring_floats));
        } else if (h.owns_kv(l)) {
            s.live.raw_k0.push_back(dev_.floats(raw_floats));
            s.saved.raw_k0.push_back(dev_.floats(raw_floats));
            s.kv_nvfp4.push_back(dev_.floats(kv_floats));
            s.blk_sum.push_back(dev_.floats(blk_floats));
        }
    }
    return s;
}

void Pass::write_positions(int64_t pos, int nb, int row0) {
    const int64_t n = h_.head_dim, half = n / 2;
    for (int t = 0; t < nb; t++) {
        float* dst = cs_pos_.f32() + (size_t)(row0 + t) * (size_t)n;
        for (int64_t i = 0; i < half; i++) {
            const double theta = (double)(pos + t) * std::pow((double)h_.rope_base, -2.0 * (double)i / (double)n);
            dst[i] = (float)std::cos(theta);
            dst[half + i] = (float)std::sin(theta);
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
    nan_.i32()[0] = 0;
    Dispatch d{enc, dev_};
    const Mat te = w_.mat(m_.tok_embd());
    d.run("gather_" + te.kernel_type, {te.w, tok_, R_}, GatherParams{h_.d, te.row_bytes, 1},
          MTLSizeMake(ceil_div(h_.d / 8, 64), in.nb, 1), n1(64));
    bar(d);
    sandwich(d, nullptr, m_.layers()[0].attn_norm, in.nb);
}

void Pass::layer(id<MTLComputeCommandEncoder> enc, State& st, const PassIn& in, uint32_t l) {
    Dispatch d{enc, dev_};
    const Kolibri1Layer& L = m_.layers()[l];
    if (h_.is_window[l])
        sliding(d, L, l, st, in);
    else
        sparse(d, L, l, st, in);
    sandwich(d, L.post_attn_norm, L.ffn_norm, in.nb);
    if (h_.is_moe(l))
        moe(d, L.moe, in.nb);
    else
        dense_ffn(d, L, in.nb);
    const T next = (l + 1 < h_.n_layer) ? m_.layers()[l + 1].attn_norm : m_.output_norm();
    sandwich(d, L.post_ffn_norm, next, in.nb);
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

void Pass::mv(Dispatch& d, const Mat& w, const Buf& x, const Buf& y, int nb) { metal::mv(d, mv_config(), w, x, y, nb); }

void Pass::sandwich(Dispatch& d, T w_post, T w_next, int nb) {
    ppart(d, "sandwich");
    const Buf wp = w_post ? w_.vec(w_post) : y_;
    const Buf wn = w_next ? w_.vec(w_next) : xn_;
    const KolibriNormParams p{h_.d, (uint32_t)nb, w_post ? 1u : 0u, w_next ? 1u : 0u, h_.rms_eps};
    d.run("kolibri_sandwich_norm", {R_, y_, wp, wn, xn_}, p, n1(nb), n1(256));
    bar(d);
}

void Pass::swiglu(Dispatch& d, const Buf& g, const Buf& u, uint32_t n) {
    if ((n & 3u) == 0u) {
        const uint32_t n4 = n >> 2u;
        d.run("swiglu_v4", {g, u}, n4, n1(ceil_div(n4, 256)), n1(256));
    } else {
        d.run("swiglu", {g, u}, n, n1(ceil_div(n, 256)), n1(256));
    }
}

void Pass::sliding_one(Dispatch& d, int slot_i, const AttnSlice& s) {
    const uint32_t nh = h_.n_head, nkv = h_.n_head_kv, hd = h_.head_dim, gqa = nh / nkv;
    const uint64_t qoff = (uint64_t)s.row0 * nh * hd * 4, kvoff = (uint64_t)s.row0 * nkv * hd * 4;
    const Buf qb = q_.at(qoff), kb = k_.at(kvoff), vb = v_.at(kvoff), ob = o_.at(qoff);
    const bool use_fa2 = gemm_ && s.nb > BMAX && gqa <= 12;
    const uint32_t parts = (!gemm_ && s.nb <= BMAX) ? slide_parts_ : 1u;
    const KolibriSlideParams p{
        nh, nkv, hd, h_.window, rcap_, (uint32_t)s.pos, (uint32_t)s.nb, parts, 1.0f / std::sqrt((float)hd)};
    if (use_fa2) {
        d.run(mvc_.mma ? "kolibri_sliding_prefill_f16" : "kolibri_sliding_prefill",
              {qb, s.st->live.slide_ring[slot_i], kb, vb, ob}, p, MTLSizeMake(ceil_div((uint64_t)s.nb, 8), nkv, 1),
              n1(32ull * gqa));
    } else if (parts > 1u) {
        d.run("kolibri_sliding_part", {qb, s.st->live.slide_ring[slot_i], kb, vb, attn_part_}, p,
              MTLSizeMake(s.nb, nkv, parts), n1(32ull * gqa));
        bar(d);
        d.run("kolibri_attn_join", {attn_part_, ob}, KolibriJoinParams{nh, (uint32_t)s.nb, parts},
              MTLSizeMake(s.nb, nh, 1), n1(32));
    } else {
        d.run("kolibri_sliding_part", {qb, s.st->live.slide_ring[slot_i], kb, vb, ob}, p, MTLSizeMake(s.nb, nkv, 1),
              n1(32ull * gqa));
    }
    bar(d);
    const uint32_t n_write = std::min<uint32_t>((uint32_t)s.nb, rcap_);
    d.run("kolibri_ring_commit", {kb, vb, s.st->live.slide_ring[slot_i]}, p,
          n1(ceil_div((uint64_t)n_write * nkv * 32u, 256)), n1(256));
}

void Pass::sliding(Dispatch& d, const Kolibri1Layer& L, uint32_t l, State& st, const PassIn& in) {
    const GatedAttentionWeights& w = L.attn;
    const uint32_t hd = h_.head_dim, nh = h_.n_head, nkv = h_.n_head_kv, nb = in.nb;
    ppart(d, "qkv");
    mv(d, w_.mat(w.q), xn_, q_, nb);
    mv(d, w_.mat(w.k), xn_, k_, nb);
    mv(d, w_.mat(w.v), xn_, v_, nb);
    bar(d);
    d.run("norm_rope", {q_, w_.vec(w.q_norm), cs_pos_}, NormRopeParams{hd, hd, hd, nh, nh * hd, h_.rms_eps},
          n1((uint64_t)nh * nb), n1(256));
    d.run("norm_rope", {k_, w_.vec(w.k_norm), cs_pos_}, NormRopeParams{hd, hd, hd, nkv, nkv * hd, h_.rms_eps},
          n1((uint64_t)nkv * nb), n1(256));
    bar(d);
    part(d, "slide_attn");
    const int si = slide_slot_[l];
    if (in.n_batch == 0) {
        sliding_one(d, si, {&st, in.pos, in.nb, 0});
    } else {
        for (int j = 0; j < in.n_batch; j++) {
            const BatchSlot& b = in.batch[j];
            sliding_one(d, si, {b.st, b.pos, b.nb, b.row0});
        }
    }
    ppart(d, "o_proj");
    mv(d, w_.mat(w.o), o_, y_, nb);
    bar(d);
}

void Pass::sparse_one(Dispatch& d, uint32_t l, int kv_i, const AttnSlice& s) {
    const uint32_t nh = h_.n_head, nkv = h_.n_head_kv, hd = h_.head_dim;
    const uint64_t qoff = (uint64_t)s.row0 * nh * hd * 4, kvoff = (uint64_t)s.row0 * nkv * hd * 4;
    const Buf qb = q_.at(qoff), kb = k_.at(kvoff), vb = v_.at(kvoff), ob = o_.at(qoff);
    const Buf& kv_buf = s.st->kv_nvfp4[kv_i];
    const Buf& blk_buf = s.st->blk_sum[kv_i];
    if (h_.owns_kv(l)) {
        const uint32_t blk0 = (uint32_t)(s.pos / h_.pool_block);
        const uint32_t blk1 = (uint32_t)((s.pos + s.nb) / h_.pool_block);
        const uint32_t n_blks = blk1 > blk0 ? blk1 - blk0 : 0u;
        const KolibriKvPackParams kp{nkv, (uint32_t)s.pos, (uint32_t)s.nb, raw_cap_, h_.pool_block, blk0, n_blks};
        if (n_blks > 0) {
            d.run("kolibri_blk_summary", {kb, s.st->live.raw_k0[kv_i], blk_buf}, kp, n1(ceil_div(n_blks, 256)),
                  n1(256));
            bar(d);
        }
        d.run("kolibri_kv_pack_nvfp4", {kb, vb, kv_buf, s.st->live.raw_k0[kv_i]}, kp,
              n1(ceil_div((uint64_t)s.nb * nkv, 256)), n1(256));
    }
    const Buf qr = q_route_.at((uint64_t)s.row0 * n_route_ * KOLIBRI_NVFP4_HEAD_BYTES);
    const Buf pm = pool_mask_.at((uint64_t)s.row0 * max_blk_);
    const Buf cb = cells_.at((uint64_t)s.row0 * max_cells_ * 4);
    const Buf nc = n_cells_.at((uint64_t)s.row0 * 4);
    const uint32_t sparts = (!gemm_ && s.nb <= BMAX) ? sparse_parts_ : 1u;
    const KolibriSparseParams sp{nh,
                                 nkv,
                                 n_route_,
                                 (uint32_t)s.pos,
                                 (uint32_t)s.nb,
                                 h_.index_topk,
                                 h_.pool_block,
                                 h_.pool_blocks,
                                 max_blk_,
                                 (uint32_t)max_ctx_,
                                 max_cells_,
                                 sparts,
                                 1.0f / ((float)n_route_ * std::sqrt((float)hd)),
                                 1.0f / std::sqrt((float)hd)};
    d.run("kolibri_q_route_pack", {qb, qr}, sp, n1(ceil_div((uint64_t)s.nb * n_route_, 256)), n1(256));
    bar(d);
    for (uint32_t t0 = 0; t0 < (uint32_t)s.nb; t0 += score_batch_) {
        const uint32_t tnb = std::min<uint32_t>(score_batch_, (uint32_t)s.nb - t0);
        const Buf qr_sub = qr.at((uint64_t)t0 * n_route_ * KOLIBRI_NVFP4_HEAD_BYTES);
        const Buf pm_sub = pm.at((uint64_t)t0 * max_blk_);
        const Buf cb_sub = cb.at((uint64_t)t0 * max_cells_ * 4);
        const Buf nc_sub = nc.at((uint64_t)t0 * 4);
        KolibriSparseParams sp_sub = sp;
        sp_sub.pos0 = (uint32_t)s.pos + t0;
        sp_sub.nb = tnb;
        const uint32_t max_n = sp_sub.pos0 + tnb;
        if (h_.is_pool_source[l]) {
            const uint32_t max_nblk = max_n / h_.pool_block + 1u;
            d.run("kolibri_pool_score", {qr_sub, blk_buf, scores_}, sp_sub,
                  MTLSizeMake(ceil_div(max_nblk, 256), tnb, 1), n1(256));
            bar(d);
            d.run("kolibri_pool_select", {scores_, pm_sub}, sp_sub, n1(tnb), n1(256));
            bar(d);
        }
        d.run("kolibri_key_score", {qr_sub, kv_buf, pm_sub, scores_}, sp_sub, MTLSizeMake(ceil_div(max_n, 256), tnb, 1),
              n1(256));
        bar(d);
        ppart(d, "key_select");
        d.run("kolibri_key_select", {scores_, cb_sub, nc_sub}, sp_sub, n1(tnb), n1(256));
        bar(d);
    }
    ppart(d, "sparse_attn");
    if (sparts > 1u) {
        d.run("kolibri_sparse_attn", {qb, kv_buf, cb, nc, attn_part_}, sp, MTLSizeMake(s.nb, nkv, sparts), n1(128));
        bar(d);
        d.run("kolibri_attn_join", {attn_part_, ob}, KolibriJoinParams{nh, (uint32_t)s.nb, sparts},
              MTLSizeMake(s.nb, nh, 1), n1(32));
    } else {
        d.run("kolibri_sparse_attn", {qb, kv_buf, cb, nc, ob}, sp, MTLSizeMake(s.nb, nkv, 1), n1(128));
    }
    bar(d);
}

void Pass::sparse(Dispatch& d, const Kolibri1Layer& L, uint32_t l, State& st, const PassIn& in) {
    const GatedAttentionWeights& w = L.attn;
    const uint32_t hd = h_.head_dim, nh = h_.n_head, nkv = h_.n_head_kv, nb = in.nb;
    ppart(d, "qkv");
    mv(d, w_.mat(w.q), xn_, q_, nb);
    if (h_.owns_kv(l)) {
        mv(d, w_.mat(w.k), xn_, k_, nb);
        mv(d, w_.mat(w.v), xn_, v_, nb);
    }
    bar(d);
    d.run("rms_rows", {q_, q_, w_.vec(w.q_norm)}, NormParams{hd, hd, hd, hd, 1, 1, h_.rms_eps, 1.0f},
          n1((uint64_t)nh * nb), n1(256));
    if (h_.owns_kv(l))
        d.run("rms_rows", {k_, k_, w_.vec(w.k_norm)}, NormParams{hd, hd, hd, hd, 1, 1, h_.rms_eps, 1.0f},
              n1((uint64_t)nkv * nb), n1(256));
    bar(d);
    part(d, "sparse_idx");
    const int ki = sparse_slot_[l];
    if (in.n_batch == 0) {
        sparse_one(d, l, ki, {&st, in.pos, in.nb, 0});
    } else {
        for (int j = 0; j < in.n_batch; j++) {
            const BatchSlot& b = in.batch[j];
            sparse_one(d, l, ki, {b.st, b.pos, b.nb, b.row0});
        }
    }
    ppart(d, "o_proj");
    mv(d, w_.mat(w.o), o_, y_, nb);
    bar(d);
}

void Pass::dense_ffn(Dispatch& d, const Kolibri1Layer& L, int nb) {
    ppart(d, "dense_ffn");
    mv(d, w_.mat(L.dense_gate), xn_, dg_, nb);
    mv(d, w_.mat(L.dense_up), xn_, du_, nb);
    bar(d);
    swiglu(d, dg_, du_, h_.dense_ff * (uint32_t)nb);
    bar(d);
    mv(d, w_.mat(L.dense_down), dg_, y_, nb);
    bar(d);
}

void Pass::moe(Dispatch& d, const MoeWeights& w, int nb) {
    const Mat router = w_.mat(w.router);
    const uint32_t used = h_.n_expert_used, slots = used * (uint32_t)nb, n_expert = router.rows;
    ppart(d, "router");
    mv(d, router, xn_, rlogits_, nb);
    bar(d);
    d.run("kolibri_route_sig_raw", {rlogits_, w_.vec(w.router_bias), ids_, ew_, nan_}, RouteParams{n_expert, used},
          n1(nb), n1(ceil_div(n_expert, 32) * 32));
    bar(d);
    part(d, "experts");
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
    mv_experts(d, c, w_.mat(w.gate_exps), xn_, g_, {{slots, ids_, h_.d, used, grouped, {}}, g});
    mv_experts(d, c, w_.mat(w.up_exps), xn_, u_, {{slots, ids_, h_.d, used, grouped, {}}, g});
    ppart(d, "shexp");
    mv(d, w_.mat(w.shexp_gate), xn_, sg_, nb);
    mv(d, w_.mat(w.shexp_up), xn_, su_, nb);
    bar(d);
    swiglu(d, g_, u_, slots * h_.expert_ff);
    swiglu(d, sg_, su_, h_.shexp_ff * (uint32_t)nb);
    bar(d);
    mv_experts(d, c, w_.mat(w.down_exps), g_, eout_, {{slots, ids_, h_.expert_ff, 1, grouped, {}}, g});
    mv(d, w_.mat(w.shexp_down), sg_, so_, nb);
    bar(d);
    d.run("kolibri_moe_sum", {eout_, ew_, so_, y_}, SumParams{h_.d, used, (uint32_t)nb},
          n1(ceil_div((uint64_t)(h_.d >> 2u) * (uint32_t)nb, 256)), n1(256));
    bar(d);
}

}  // namespace tona::metal::kol
