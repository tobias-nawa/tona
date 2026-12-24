// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Encoders of the layer parts for nb tokens: n-gram embedding, DeltaNet, QSA and MoE
// (engine/models/qwen4exp/ref/ref_qwen4exp.cpp, same names)
#include <algorithm>
#include <cmath>

#include "backends/metal/host_math.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/models/qwen4exp/pass.h"

namespace tona::metal {

namespace {

MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

struct TokSlot {
    SeqState* st;
    int64_t pos;
};

TokSlot token_slot(const PassIn& in, SeqState& st, int t) {
    if (in.n_batch == 0) return {&st, in.pos + t};
    for (int j = 0; j < in.n_batch; j++) {
        const BatchSlot& b = in.batch[j];
        if (t >= b.row0 && t < b.row0 + b.nb) return {b.st, b.pos + (t - b.row0)};
    }
    return {&st, in.pos + t};
}

}  // namespace

void Pass::swiglu(Dispatch& d, const Buf& g, const Buf& u, uint32_t n) {
    if (n % 4 == 0 && g.off % 16 == 0 && u.off % 16 == 0) {
        const uint32_t n4 = n / 4;
        d.run("swiglu_v4", {g, u}, u32(n4), n1(ceil_div(n4, 256)), n1(256));
    } else {
        d.run("swiglu", {g, u}, u32(n), n1(ceil_div(n, 256)), n1(256));
    }
}

void Pass::copy_f32(Dispatch& d, const Buf& src, const Buf& dst, uint32_t n) {
    if (n % 4 == 0 && src.off % 16 == 0 && dst.off % 16 == 0) {
        const uint32_t n4 = n / 4;
        d.run("copy_f32_v4", {src, dst}, u32(n4), n1(ceil_div(n4, 256)), n1(256));
    } else {
        d.run("copy_f32", {src, dst}, u32(n), n1(ceil_div(n, 256)), n1(256));
    }
}

void Pass::ple(Dispatch& d, const Layer& L, SeqState& st, const PassIn& in) {
    const Hparams& h = h_;
    const int nb = in.nb;
    d.run("gather_" + ple_.kernel_type, {s_.ple_stage, s_.ple_rows, s_.e}, GatherParams{h.ple_dim, ple_.row_bytes, 1},
          MTLSizeMake(ceil_div(h.ple_dim / 8, 64), (NSUInteger)h.ple_heads * nb, 1), MTLSizeMake(64, 1, 1));
    mv(d, w_.mat(L.ple_key), s_.e, s_.key, nb);
    mv(d, w_.mat(L.ple_value), s_.e, s_.val, nb);
    const uint32_t ring_cap = ple_ring_cap(h);
    const auto mix = [&](Recurrent& r, int row0, int n) {
        const uint64_t hc_dim = (uint64_t)h.n_hc * h.d;
        d.run("ple_mix",
              {s_.R.at((uint64_t)row0 * hc_dim * 4), s_.key.at((uint64_t)row0 * hc_dim * 4),
               s_.val.at((uint64_t)row0 * h.d * 4), w_.vec(L.ple_norm_key), w_.vec(L.ple_norm_query),
               w_.vec(L.ple_norm_conv), w_.vec(L.ple_conv1d), r.ple_ring},
              PleParams{h.d, h.n_hc, h.ple_conv, h.ple_ngram, ring_cap, r.start, (uint32_t)n, h.rms_eps}, n1(h.n_hc),
              n1(256));
    };
    if (in.n_batch == 0) return mix(st.live, 0, nb);
    for (int j = 0; j < in.n_batch; j++) mix(in.batch[j].st->live, in.batch[j].row0, in.batch[j].nb);
}

// A decode pass keeps the recurrence's inputs per layer (st.keep), so commit(m < nb) can replay it (replay_dn)
void Pass::deltanet(Dispatch& d, const Layer& L, int i, SeqState& st, const PassIn& in) {
    const Hparams& h = h_;
    const uint32_t nv = h.dn_v_heads, vd = h.dn_v_dim(), ch = 2 * h.dn_k_dim() + vd;
    const int nb = in.nb;
    const bool keep = !gemm_ && nb <= BMAX && in.n_batch == 0;
    const DnIn dn{keep ? st.keep.qkv[i] : s_.qkv, keep ? st.keep.alpha[i] : s_.alpha, keep ? st.keep.beta[i] : s_.beta,
                  nb};
    const DnParams p{ch, h.dn_conv, h.dn_k_heads, nv, (uint32_t)nb, h.rms_eps};
    part(d, "dn_proj");
    mv(d, w_.mat(L.qkv), s_.mixed, dn.qkv, nb);
    mv(d, w_.mat(L.gate), s_.mixed, s_.z, nb);
    mv(d, w_.mat(L.beta), s_.mixed, dn.beta, nb);
    mv(d, w_.mat(L.alpha), s_.mixed, dn.alpha, nb);
    part(d, "dn_scan");
    if (in.n_batch == 0) {
        dn_recur(d, L, i, st.live, dn, s_.o);
    } else {
        for (int j = 0; j < in.n_batch; j++) {
            const BatchSlot& b = in.batch[j];
            const Buf sq = s_.qkv.at((uint64_t)b.row0 * ch * 4), sa = s_.alpha.at((uint64_t)b.row0 * nv * 4);
            const Buf sb = s_.beta.at((uint64_t)b.row0 * nv * 4);
            if (b.nb > 1) {
                copy_f32(d, sq, b.st->keep.qkv[i], (uint32_t)b.nb * ch);
                copy_f32(d, sa, b.st->keep.alpha[i], (uint32_t)b.nb * nv);
                copy_f32(d, sb, b.st->keep.beta[i], (uint32_t)b.nb * nv);
            }
            dn_recur(d, L, i, b.st->live, {sq, sa, sb, b.nb}, s_.o.at((uint64_t)b.row0 * vd * 4));
        }
    }
    d.run("dn_out", {s_.o, s_.z, w_.vec(L.ssm_norm)}, p, n1(ceil_div((uint64_t)nv * nb, 4)), n1(128));
    part(d, "dn_proj");
    mv(d, w_.mat(L.ssm_out), s_.o, s_.y, nb);
}

// Conv window, L2 norm and state step of in.nb tokens; the outputs into s_.conv and out
void Pass::dn_recur(Dispatch& d, const Layer& L, int i, Recurrent& r, const DnIn& in, const Buf& out) {
    const Hparams& h = h_;
    const uint32_t nv = h.dn_v_heads;
    const DnParams p{2 * h.dn_k_dim() + h.dn_v_dim(), h.dn_conv, h.dn_k_heads, nv, (uint32_t)in.nb, h.rms_eps};
    if (in.nb > 32) {
        d.run("dn_conv_prefill", {in.qkv, r.dn_win[i], w_.vec(L.conv1d), s_.conv}, p,
              MTLSizeMake(ceil_div(p.ch, 256), ceil_div(p.nb, 32), 1), n1(256));
        d.run("dn_conv_win", {in.qkv, r.dn_win[i], r.dn_win[i]}, p, n1(ceil_div(p.ch, 256)), n1(256));
    } else {
        d.run("dn_conv", {in.qkv, r.dn_win[i], r.dn_win[i], w_.vec(L.conv1d), s_.conv}, p, n1(ceil_div(p.ch, 256)),
              n1(256));
    }
    d.run("dn_l2", {s_.conv}, p, n1(ceil_div(2ull * h.dn_k_heads * in.nb, 4)), n1(128));
    if (env::integer("TONA_METAL_DN_SUB8", 1) != 0)
        d.run(in.nb <= 8 ? "dn_step_sub8_dec" : "dn_step_sub8",
              {r.dn_state[i], r.dn_state[i], s_.conv, in.alpha, in.beta, w_.vec(L.dt_bias), w_.vec(L.a), out}, p,
              MTLSizeMake(8, nv, 1), n1(128));
    else
        d.run("dn_step",
              {r.dn_state[i], r.dn_state[i], s_.conv, in.alpha, in.beta, w_.vec(L.dt_bias), w_.vec(L.a), out}, p,
              MTLSizeMake(2, nv, 1), n1(256));
}

void Pass::replay_dn(id<MTLComputeCommandEncoder> enc, SeqState& st, int m) {
    Dispatch d{enc, dev_};
    for (uint32_t l = 0; l < h_.n_layer; l++) {
        if (h_.is_qsa(l)) continue;
        const int i = slot_of_layer_[l];
        dn_recur(d, m_.layers()[l], i, st.live, DnIn{st.keep.qkv[i], st.keep.alpha[i], st.keep.beta[i], m}, s_.o);
    }
}

// The raw indexer keys of the pass into idx_k_tmp; the pool rows of the blocks they complete (the earlier keys of a
// block from the ring); then the keys later passes still need into the ring. The MTP head's layers (i >= the QSA
// layers of the target) keep every key: their buffer takes the place of the ring with ring = 0.
void Pass::raw_keys(Dispatch& d, const Layer& L, int i, SeqState& st, const PassIn& in) {
    const Hparams& h = h_;
    const uint32_t idim = h.idx_dim, blk = h.idx_block;
    const bool target = i < mb_.slot;
    const uint32_t ring = target ? raw_ring_slots(h) : 0;
    auto ring_of = [&](SeqState& s) { return target ? s.live.raw_ring[i] : s.extra_raw[i - mb_.slot]; };
    mv(d, w_.mat(L.idx_k), s_.mixed, s_.idx_k_tmp, in.nb);
    if (in.n_batch == 0 && blocks_.size() > 1) {
        d.run("idx_pool_batch", {s_.idx_k_tmp, ring_of(st), st.idx_pool[i], w_.vec(L.idx_k_norm), s_.cs_blk},
              PoolParams{idim, blk, (uint32_t)blocks_[0].pos, h.rope_dims, h.rms_eps, (uint32_t)in.pos, 0, ring},
              n1(blocks_.size()), n1(256));
    } else {
        for (size_t j = 0; j < blocks_.size(); j++) {
            const BatchSlot one{&st, in.pos, 0, in.nb, nullptr};
            const BatchSlot& b = in.n_batch > 0 ? in.batch[blocks_[j].slot] : one;
            const PoolParams p{
                idim, blk, (uint32_t)blocks_[j].pos, h.rope_dims, h.rms_eps, (uint32_t)b.pos, (uint32_t)b.row0, ring};
            d.run("idx_pool",
                  {s_.idx_k_tmp, ring_of(*b.st), b.st->idx_pool[i], w_.vec(L.idx_k_norm),
                   s_.cs_blk.at(j * h.rope_dims * 4)},
                  p, n1(1), n1(256));
        }
    }
    auto store = [&](SeqState& s, int64_t pos, int row0, int nb) {
        const int64_t first = ring ? std::max<int64_t>(pos, pos + nb - ring) : pos;
        const uint32_t n = (uint32_t)(pos + nb - first);
        d.run("raw_store", {s_.idx_k_tmp, ring_of(s)},
              RawStoreParams{idim, (uint32_t)pos, (uint32_t)row0, (uint32_t)first, n, ring},
              n1(ceil_div((uint64_t)n * idim, 256)), n1(256));
    };
    if (in.n_batch == 0) store(st, in.pos, 0, in.nb);
    for (int j = 0; j < in.n_batch; j++) store(*in.batch[j].st, in.batch[j].pos, in.batch[j].row0, in.batch[j].nb);
}

// K and V of nb rows from row0 of k_tmp and v_tmp into the cache of st at pos: copied, or converted to half
void Pass::kv_store(Dispatch& d, int i, SeqState& st, int64_t pos, int row0, int nb) {
    const uint32_t row = h_.n_head_kv * h_.head_dim, n = (uint32_t)nb * row;
    if (!kv_fp16_) {
        copy_f32(d, s_.k_tmp.at((uint64_t)row0 * row * 4), st.kv_k[i].at((uint64_t)pos * row * 4), n);
        copy_f32(d, s_.v_tmp.at((uint64_t)row0 * row * 4), st.kv_v[i].at((uint64_t)pos * row * 4), n);
        return;
    }
    const uint32_t n4 = n / 4;  // row is a multiple of 4 (head_dim 256)
    d.run("f32_to_f16_v4", {s_.k_tmp.at((uint64_t)row0 * row * 4), st.kv_k[i].at((uint64_t)pos * row * 2)}, u32(n4),
          n1(ceil_div(n4, 256)), n1(256));
    d.run("f32_to_f16_v4", {s_.v_tmp.at((uint64_t)row0 * row * 4), st.kv_v[i].at((uint64_t)pos * row * 2)}, u32(n4),
          n1(ceil_div(n4, 256)), n1(256));
}

// What later tokens read of these nb positions: raw indexer keys, the pool rows of the blocks they complete, K and V
void Pass::qsa_kv(Dispatch& d, const Layer& L, int i, SeqState& st, const PassIn& in) {
    const Hparams& h = h_;
    const uint32_t hd = h.head_dim, nkv = h.n_head_kv, row = nkv * hd;
    const int nb = in.nb;
    part(d, "indexer");
    raw_keys(d, L, i, st, in);
    part(d, "attn_proj");
    if (in.n_batch == 0 && !kv_fp16_) {
        const uint64_t at = (uint64_t)in.pos * row * 4;
        mv(d, w_.mat(L.k), s_.mixed, st.kv_k[i].at(at), nb);
        d.run("norm_rope", {st.kv_k[i].at(at), w_.vec(L.k_norm), s_.cs_pos},
              NormRopeParams{hd, hd, h.rope_dims, nkv, row, h.rms_eps}, n1((uint64_t)nkv * nb), n1(256));
        mv(d, w_.mat(L.v), s_.mixed, st.kv_v[i].at(at), nb);
        return;
    }
    mv(d, w_.mat(L.k), s_.mixed, s_.k_tmp, nb);
    d.run("norm_rope", {s_.k_tmp, w_.vec(L.k_norm), s_.cs_pos},
          NormRopeParams{hd, hd, h.rope_dims, nkv, row, h.rms_eps}, n1((uint64_t)nkv * nb), n1(256));
    mv(d, w_.mat(L.v), s_.mixed, s_.v_tmp, nb);
    if (in.n_batch == 0) kv_store(d, i, st, in.pos, 0, nb);
    for (int j = 0; j < in.n_batch; j++)
        kv_store(d, i, *in.batch[j].st, in.batch[j].pos, in.batch[j].row0, in.batch[j].nb);
}

// Indexer: keys and values first (qsa_kv), then per token score the blocks and pick its cells. A token reads only pool
// rows of blocks complete at its position.
void Pass::qsa(Dispatch& d, const Layer& L, int i, SeqState& st, const PassIn& in) {
    const Hparams& h = h_;
    const uint32_t idim = h.idx_dim, blk = h.idx_block, nb = in.nb;
    qsa_kv(d, L, i, st, in);
    part(d, "indexer");
    mv(d, w_.mat(L.idx_q), s_.mixed, s_.qi, nb);
    const uint32_t q_row = h.idx_heads * idim;
    d.run("norm_rope", {s_.qi, w_.vec(L.idx_q_norm), s_.cs_pos},
          NormRopeParams{idim, idim, h.rope_dims, h.idx_heads, q_row, h.rms_eps}, n1((uint64_t)h.idx_heads * nb),
          n1(256));
    if (gemm_) {
        qsa_select(d, i, st, in);
        qsa_attend(d, L, i, st, in);
        return;
    }
    for (uint32_t t = 0; t < nb; t++) {
        const TokSlot ts = token_slot(in, st, (int)t);
        const QsaCells c = qsa_cells(ts.pos, blk, h.idx_top_k);
        if (c.top_blocks == 0) continue;
        const uint32_t n_pool = (uint32_t)c.n_pool;
        d.run("idx_score", {s_.qi.at((uint64_t)t * q_row * 4), ts.st->idx_pool[i], s_.score},
              ScoreParams{idim, h.idx_heads, n_pool}, n1(ceil_div(n_pool, 8)), n1(256));
        d.run("idx_top_r", {s_.score, s_.cells.at((uint64_t)t * cell_cap_ * 4)},
              TopParams{n_pool, (uint32_t)c.top_blocks, blk}, n1(1), n1(1024));
    }
    qsa_attend(d, L, i, st, in);
}

// Q with its gate, attention per token over its cells, output projection
void Pass::qsa_attend(Dispatch& d, const Layer& L, int i, SeqState& st, const PassIn& in) {
    const Hparams& h = h_;
    const uint32_t hd = h.head_dim, nkv = h.n_head_kv, nq = h.n_head * hd, nb = in.nb;
    part(d, "attn_proj");
    mv(d, w_.mat(L.q), s_.mixed, s_.qfull, nb);
    d.run("norm_rope", {s_.qfull, w_.vec(L.q_norm), s_.cs_pos},
          NormRopeParams{hd, 2 * hd, h.rope_dims, h.n_head, 2 * nq, h.rms_eps}, n1((uint64_t)h.n_head * nb), n1(256));
    part(d, "attend");
    if (gemm_) attend_tiles(d, i, st, in);
    for (uint32_t t = 0; t < nb && !gemm_; t++) {
        const TokSlot ts = token_slot(in, st, (int)t);
        const QsaCells c = qsa_cells(ts.pos, h.idx_block, h.idx_top_k);
        // Split over the cells: 24 threadgroups serial over 2051 cells took 26 ms of a 66 ms pass at position 2048
        // (research/measurements/2026-11-11-mac-decode-position.md)
        const AttnParams p{h.n_head, nkv, hd, (uint32_t)c.count(), 1.0f / std::sqrt((float)hd)};
        const Buf qt = s_.qfull.at((uint64_t)t * 2 * nq * 4);
        d.run(kv_fp16_ ? "attend_part_f16" : "attend_part",
              {qt, ts.st->kv_k[i], ts.st->kv_v[i], s_.cells.at((uint64_t)t * cell_cap_ * 4), attn_part_}, p,
              MTLSizeMake(ceil_div(p.ncells, ATTN_PART), h.n_head, 1), n1(256));
        d.run("attend_join", {qt, attn_part_, s_.o.at((uint64_t)t * nq * 4)}, p, n1(h.n_head), n1(256));
    }
    part(d, "attn_proj");
    mv(d, w_.mat(L.o), s_.o, s_.y, nb);
}

// Prefill: the scores of all tokens as matrix products, then per token its top blocks as a bitmap (qsa_prefill.metal)
// Score and select read pos / blk pool rows per token, so their time grows with the context (0.37 s per 2048-token
// chunk at 62K, research/measurements/2026-12-22-mac-qwen4-64k-prefill-stall.md). They run in slices of their own
// command buffer, sized from the measured GPU time like the attention; every token computes the same as in one piece.
void Pass::qsa_select(Dispatch& d, int i, SeqState& st, const PassIn& in) {
    const Hparams& h = h_;
    const uint32_t blk = h.idx_block, q_row = h.idx_heads * h.idx_dim, bm_row = pool_cap_ / 32;
    for (uint32_t t = 0; t < (uint32_t)in.nb;) {
        const uint64_t pos = (uint64_t)in.pos + t;
        const uint32_t sl = select_sizer_.next(pos, (uint32_t)in.nb - t);
        const uint32_t n_pool = (uint32_t)((pos + sl) / blk);
        if (n_pool > 0) {  // else every cell of the slice is in a block in progress
            select_slices.push_back({pos, sl});
            part(d, "select");
            const Buf score = s_.tscore.at((uint64_t)t * pool_cap_ * 4);
            const ScoreTParams sp{h.idx_dim, h.idx_heads, q_row, pool_cap_, (uint32_t)pos, sl, blk};
            d.run("idx_score_t", {s_.qi.at((uint64_t)t * q_row * 4), st.idx_pool[i], score}, sp,
                  MTLSizeMake(ceil_div(n_pool, 32), ceil_div(sl, 8), 1), n1(128));
            const SelectParams cp{(uint32_t)pos, blk, h.idx_top_k / blk, pool_cap_, bm_row};
            d.run("idx_select", {score, s_.bits.at((uint64_t)t * bm_row * 4)}, cp, n1(sl), n1(1024));
        }
        t += sl;
    }
}

// attend_g for this shape, nullptr for attend_t. attend_g holds a token's blocks and cells in threadgroup memory: at
// most 2056 cells (QG_CELLS, top_k plus one block in progress) in blocks of at least 4, 8 to 16 query heads per KV head
static const char* gather_kernel(const Hparams& h, bool on, bool fp16) {
    const uint32_t group = h.n_head / h.n_head_kv;
    if (!on || group < 8 || group > 16 || h.idx_block < 4 || h.idx_top_k + h.idx_block > 2056) return nullptr;
    if (group > 8) return fp16 ? "attend_g2_f16" : "attend_g2";
    return fp16 ? "attend_g_f16" : "attend_g";
}

// Prefill: attention in tiles of 8 tokens × 3 query heads of one KV head
void Pass::attend_tiles(Dispatch& d, int i, SeqState& st, const PassIn& in) {
    const Hparams& h = h_;
    const uint32_t hd = h.head_dim, nq = h.n_head * hd, group = h.n_head / h.n_head_kv;
    if (hd != 256 || 8 % h.idx_block)
        throw std::runtime_error("Metal: attend_t needs head_dim 256 and blocks dividing 8");
    AttnTParams p{h.n_head,
                  h.n_head_kv,
                  hd,
                  2 * nq,
                  nq,
                  h.idx_block,
                  (uint32_t)in.pos,
                  (uint32_t)in.nb,
                  pool_cap_ / 32,
                  0,
                  1.0f / std::sqrt((float)hd)};
    const bool dense_prefix = mma_ && (uint64_t)in.pos + (uint64_t)in.nb <= h.idx_top_k;
    const char* g_kernel = gather_kernel(h, qsa_gather_, kv_fp16_);
    // Adaptive slices sized by GPU command-buffer time (#179), each its own command buffer in prefill
    for (uint32_t t = 0; t < (uint32_t)in.nb;) {
        const uint32_t sl = attn_sizer_.next((uint64_t)in.pos + t, (uint32_t)in.nb - t);
        attend_slices.push_back({(uint64_t)in.pos + t, sl});
        if (t > 0) part(d, "attend");
        if (dense_prefix) {
            const AttnPParams dp{h.n_head, h.n_head_kv, hd, 2 * nq, nq, (uint32_t)in.pos, t, (uint32_t)in.nb, p.scale};
            d.run(kv_fp16_ ? "attend_prefill_256_g_f16" : "attend_prefill_256_g",
                  {s_.qfull, st.kv_k[i], st.kv_v[i], s_.o}, dp,
                  MTLSizeMake(ceil_div(sl, 8), h.n_head_kv, ceil_div(group, 8)), n1(512));
        } else if (g_kernel) {
            p.t_base = t;
            // One token and KV head per threadgroup, the query heads of the group together (qsa_gather.metal)
            d.run(g_kernel, {s_.qfull, st.kv_k[i], st.kv_v[i], s_.bits, s_.o}, p, MTLSizeMake(sl, h.n_head_kv, 1),
                  n1(128));
        } else {
            p.t_base = t;
            // One query head per threadgroup (qsa_prefill.metal)
            d.run(kv_fp16_ ? "attend_t_f16" : "attend_t", {s_.qfull, st.kv_k[i], st.kv_v[i], s_.bits, s_.o}, p,
                  MTLSizeMake(ceil_div(sl, 8), h.n_head_kv, group), n1(128));
        }
        t += sl;
    }
}

// Routed experts: one slot per (token, chosen expert); slot s of the up mat-vecs reads token s / used. The expert count
// is the router's (164 in the cut Coder, 512 in the MTP head). With the arena (arena.h) the pass stops after the router
// ("cold": the runner reads the cold experts) and computes the shared expert and the grouping meanwhile; it waits
// only before the routed experts ("cold_wait"). The same kernels on the same inputs: the same bits.
void Pass::moe(Dispatch& d, const Layer& L, int nb) {
    const Hparams& h = h_;
    const Mat router = w_.mat(L.router);
    const uint32_t used = h.n_expert_used, slots = used * nb, n_expert = router.rows;
    part(d, "router");
    mv(d, router, s_.mixed, s_.rlogits, nb);
    d.run("route", {s_.rlogits, s_.ids, s_.ew, s_.nan}, RouteParams{n_expert, used}, n1(nb), n1(1024));
    Arena* ar = w_.arena();
    const bool arena = ar && ar->holds(L.gate_exps);
    // A single token has one slot per expert: no grouping (the dispatch would cost ~20 µs per layer)
    const bool grouped = gemm_ || nb > 1;
    if (arena) {
        if (!split) throw std::logic_error("Metal: an arena layer in a pass without the cold-read split");
        cold_layer_ = ar->layer_of(L.gate_exps);
        part(d, "cold");
        const uint32_t next = cold_layer_ + 1;
        ahead_now_ = ahead_logits_.b && !gemm_ && next < h.n_layer && ar->holds(m_.layers()[next].gate_exps);
        if (ahead_now_) predict(d, next, nb), part(d, "ahead");
        shared_expert(d, L, nb);
        if (grouped) group(d, n_expert, slots);
        part(d, "cold_wait");
    } else {
        part(d, "experts");
        if (grouped) group(d, n_expert, slots);
    }
    const auto mat = [&](T t) {
        if (!arena) return w_.mat(t);
        return Weights::shape(*t);  // the table holds the addresses
    };
    const auto tab = [&](T t) { return arena ? ar->table(t) : Buf{}; };
    const Slots sl_in{slots, s_.ids, h.d, used, grouped, tab(L.gate_exps)};
    const Route rt_in{sl_in, {s_.goff, s_.perm, s_.glist}};
    if (!mv_experts_swiglu(d, mv_config(), {mat(L.gate_exps), mat(L.up_exps)}, s_.mixed, s_.g, rt_in)) {
        mv_experts(d, mat(L.gate_exps), s_.mixed, s_.g, sl_in);
        mv_experts(d, mat(L.up_exps), s_.mixed, s_.u, {slots, s_.ids, h.d, used, grouped, tab(L.up_exps)});
        swiglu(d, s_.g, s_.u, slots * h.expert_ff);
    }
    part(d, "experts_down");
    mv_experts(d, mat(L.down_exps), s_.g, s_.eout, {slots, s_.ids, h.expert_ff, 1, grouped, tab(L.down_exps)});
    if (!arena) shared_expert(d, L, nb);
    d.run("moe_sum", {s_.eout, s_.ew, s_.so, s_.gd, s_.y}, SumParams{h.d, used, (uint32_t)nb},
          n1(ceil_div((uint64_t)h.d * nb, 256)), n1(256));
}

// The next layer's router on this layer's input: which experts it will likely route to, so that the runner can read
// the cold ones while the GPU computes this layer (as Pre-gated MoE, Hwang et al. 2024)
void Pass::predict(Dispatch& d, uint32_t l, int nb) {
    const Layer& L = m_.layers()[l];
    const Mat router = w_.mat(L.router);
    // =2: the next layer's own gated read of the residual as it is now (before this layer's experts), =1: this
    // layer's read
    if (ahead_hc_.mixed.b) hc_mix_to(d, L.gr_ffn, nb, ahead_hc_);
    mv(d, router, ahead_hc_.mixed.b ? ahead_hc_.mixed : s_.mixed, ahead_logits_, nb);
    d.run("route", {ahead_logits_, ahead_ids_, ahead_ew_, ahead_nan_}, RouteParams{router.rows, ahead_k_}, n1(nb),
          n1(1024));
}

void Pass::group(Dispatch& d, uint32_t n_expert, uint32_t slots) {
    gemm_split_ = gemm_ ? gemm_moe_split(slots, n_expert) : 0u;
    d.run("moe_group_fast", {s_.ids, s_.goff, s_.perm, s_.glist},
          GroupParams{n_expert, slots, gemm_ ? gemm_split_ : mvg_split_}, n1(1), n1(1024));
}

void Pass::shared_expert(Dispatch& d, const Layer& L, int nb) {
    part(d, "shared_exp");
    mv(d, w_.mat(L.shexp_gate), s_.mixed, s_.sg, nb);
    mv(d, w_.mat(L.shexp_up), s_.mixed, s_.su, nb);
    swiglu(d, s_.sg, s_.su, h_.shexp_ff * nb);
    mv(d, w_.mat(L.shexp_down), s_.sg, s_.so, nb);
    mv(d, w_.mat(L.shexp_gate_inp), s_.mixed, s_.gd, nb);
}

}  // namespace tona::metal
