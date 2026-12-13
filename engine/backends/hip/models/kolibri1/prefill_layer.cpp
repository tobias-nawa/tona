// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 prefill sequence: sandwich RMSNorm, sliding-window ring attention, NVFP4 sparse attention, leading
// dense SwiGLU FFN, and raw-logit sigmoid+bias MoE with ungated shared expert.
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "backends/hip/kernels/prefill_check.h"
#include "backends/hip/kernels/prefill_kernels.h"
#include "backends/hip/models/kolibri1/prefill.h"
#include "backends/hip/runtime/alloc_trace.h"
#include "backends/hip/runtime/mega_types.h"
#include "backends/hip/runtime/mega_util.h"
#include "models/kolibri1/kolibri1.h"

namespace tona::gpu {

namespace {

struct KolibriAttnBufs {
    float *q, *k, *v, *scores;
    uint8_t* sel;
    _Float16* o16;
};

KolibriAttnBufs carve_kolibri_attn(Carve& p, const PfDims& D, int C, int64_t max_ctx) {
    KolibriAttnBufs b{};
    b.q = p.take<float>((size_t)C * D.nh * D.hd);
    b.k = p.take<float>((size_t)C * D.nkv * D.hd);
    b.v = p.take<float>((size_t)C * D.nkv * D.hd);
    b.scores = p.take<float>((size_t)C * max_ctx);
    b.sel = p.take<uint8_t>((size_t)C * max_ctx);
    b.o16 = p.take<_Float16>((size_t)C * D.nh * D.hd);
    return b;
}

struct KolibriDenseBufs {
    float *g, *u;
    _Float16* a16;
};

KolibriDenseBufs carve_kolibri_dense(Carve& p, int dense_ff, int C) {
    KolibriDenseBufs b{};
    b.g = p.take<float>((size_t)C * dense_ff);
    b.u = p.take<float>((size_t)C * dense_ff);
    b.a16 = p.take<_Float16>((size_t)C * dense_ff);
    return b;
}

}  // namespace

template <>
class PrefillRun::Step<Kolibri1PrefillTag> {
public:
    explicit Step(PrefillRun& r)
        : r_(r), M(r.M), D(r.D), B(r.B), st(r.st), C(r.C), n(r.n), pos0(r.pos0), arena_end(r.arena_end) {}

    void body(uint32_t l, int j) {
        const Kolibri1Hparams& h = model_as<Kolibri1Model>(M.m_).hp();
        Kolibri1PfRes& res = Kolibri1PfRes::mut(M.pf_arch_);
        M.beat("prefill", (int)l);
        if (l == 0) embed_chunk(j);
        if (h.is_window[l])
            sliding_layer(l, h, res);
        else
            sparse_layer(l, j, h, res);
        launch_kolibri_sandwich16({B.R, B.y, res.post_attn[l], res.norm_ffn[l], B.mixed16, D.d, D.eps}, n, st);
        if (h.is_moe(l))
            moe_layer(l, (uint32_t)M.moe_.moe_ordinal(l), j, res);
        else
            dense_layer(l, (int)h.dense_ff, res);
        const bool last = l + 1 == h.n_layer;
        launch_kolibri_sandwich16(
            {B.R, B.y, res.post_ffn[l], last ? nullptr : res.norm_attn[l + 1], last ? nullptr : B.mixed16, D.d, D.eps},
            n, st);
    }

    void resume(uint32_t l) {
        launch_kolibri_sandwich16(
            {B.R, nullptr, nullptr, Kolibri1PfRes::of(M.pf_arch_).norm_attn[l], B.mixed16, D.d, D.eps}, n, st);
    }

    void head_input() {
        launch_kolibri_sandwich16(
            {B.R, nullptr, nullptr, Kolibri1PfRes::of(M.pf_arch_).head_norm, B.mixed16, D.d, D.eps}, n, st);
    }

private:
    void embed_chunk(int j) {
        const float* e = (*r_.job_.emb)(j * C, n);
        HIPCHECK(hipMemcpyAsync(B.R, e, (size_t)n * D.d * sizeof(float), hipMemcpyHostToDevice, st));
        launch_kolibri_sandwich16(
            {B.R, nullptr, nullptr, Kolibri1PfRes::of(M.pf_arch_).norm_attn[0], B.mixed16, D.d, D.eps}, n, st);
    }

    void sliding_layer(uint32_t l, const Kolibri1Hparams& h, const Kolibri1PfRes& res) {
        Carve p{B.phase, 0, arena_end};
        const KolibriAttnBufs b = carve_kolibri_attn(p, D, C, 0);
        const PfGatedAttn& A = M.pf_[l].attn;
        r_.share_x8(true);
        r_.gemmq(A.q, B.mixed16, D.d, b.q, D.nh * D.hd, n);
        r_.gemmq(A.k, B.mixed16, D.d, b.k, D.nkv * D.hd, n);
        r_.gemmq(A.v, B.mixed16, D.d, b.v, D.nkv * D.hd, n);
        r_.share_x8(false);
        launch_kolibri_sliding_prefill({b.q, b.k, b.v, A.q_norm, A.k_norm, res.ring[l], b.o16, pos0, n, D.nh, D.nkv,
                                        (int)h.window, (int)h.window + MEGA_BMAX, D.eps, D.base},
                                       st);
        r_.gemmq_out(A.o, b.o16, D.nh * D.hd, B.y, D.d, n);
    }

    void sparse_layer(uint32_t l, int j, const Kolibri1Hparams& h, Kolibri1PfRes& res) {
        Carve p{B.phase, 0, arena_end};
        const KolibriAttnBufs b = carve_kolibri_attn(p, D, C, M.sstride_);
        const PfGatedAttn& A = M.pf_[l].attn;
        const bool owns = h.owns_kv(l);
        r_.share_x8(true);
        r_.gemmq(A.q, B.mixed16, D.d, b.q, D.nh * D.hd, n);
        if (owns) {
            r_.gemmq(A.k, B.mixed16, D.d, b.k, D.nkv * D.hd, n);
            r_.gemmq(A.v, B.mixed16, D.d, b.v, D.nkv * D.hd, n);
        }
        r_.share_x8(false);
        const int64_t pool_lim = (int64_t)h.pool_blocks * h.pool_block;
        const bool need_pool = pos0 + n > pool_lim;
        const int max_blk = need_pool ? kolibri_pf_pool_max_blk(r_.pos_all + r_.job_.n, (int)h.pool_block)
                                      : (int)((M.max_ctx_ + h.pool_block - 1) / h.pool_block) + 1;
        uint8_t* pool_mask = nullptr;
        if (need_pool) {
            const size_t bytes = kolibri_pf_pool_mask_bytes(r_.layered, r_.job_.n, C, max_blk);
            uint8_t* base = res.ensure_pool_mask(bytes, st);
            pool_mask = base + kolibri_pf_pool_mask_offset(r_.layered, j, C, max_blk);
        }
        launch_kolibri_sparse_prefill({b.q,
                                       b.k,
                                       b.v,
                                       A.q_norm,
                                       A.k_norm,
                                       A.kv,
                                       res.blk_sum[l],
                                       res.raw_k0[l],
                                       b.sel,
                                       pool_mask,
                                       b.scores,
                                       b.o16,
                                       pos0,
                                       n,
                                       D.nh,
                                       D.nkv,
                                       owns ? 1 : 0,
                                       h.is_pool_source[l] ? 1 : 0,
                                       (int)h.index_topk,
                                       (int)h.pool_block,
                                       (int)h.pool_blocks,
                                       max_blk,
                                       (int)M.max_ctx_,
                                       D.eps},
                                      st);
        r_.gemmq_out(A.o, b.o16, D.nh * D.hd, B.y, D.d, n);
    }

    void dense_layer(uint32_t l, int dense_ff, const Kolibri1PfRes& res) {
        Carve p{B.phase, 0, arena_end};
        const KolibriDenseBufs b = carve_kolibri_dense(p, dense_ff, C);
        r_.share_x8(true);
        r_.gemmq(res.dense_gate[l], B.mixed16, D.d, b.g, dense_ff, n);
        r_.gemmq(res.dense_up[l], B.mixed16, D.d, b.u, dense_ff, n);
        r_.share_x8(false);
        launch_swiglu16({b.g, b.u, b.a16, 0, n, dense_ff}, st);
        r_.gemmq_out(res.dense_down[l], b.a16, dense_ff, B.y, D.d, n);
    }

    void moe_layer(uint32_t l, uint32_t ord, int j, const Kolibri1PfRes& res) {
        const MoeBufs b = r_.moe_buffers();
        const PfLayer& F = M.pf_[l];
        const int E = (int)M.experts_.experts(ord);
        r_.gemmq_f16(F.moe.router, B.mixed16, D.d, b.rl, E, n);
        HIPCHECK(hipMemsetAsync(b.cnt_d, 0, route_count_words(D.max_e) * sizeof(int32_t), st));
        launch_kolibri_route_raw({b.rl, res.router_bias[ord], b.sel, b.sw, b.cnt_d, n, E, D.ne, D.max_e}, st);
        HIPCHECK(hipMemcpyAsync(M.pf_hostc_, b.cnt_d, E * sizeof(int32_t), hipMemcpyDeviceToHost, st));
        HIPCHECK(hipMemcpyAsync(M.pf_hostc_ + route_nan_word(D.max_e), b.cnt_d + route_nan_word(D.max_e),
                                sizeof(int32_t), hipMemcpyDeviceToHost, st));
        r_.route_finish(b, E);
        r_.share_x8(true);
        r_.gemmq(F.moe.sh_gate, B.mixed16, D.d, b.sg, D.sff, n);
        r_.gemmq(F.moe.sh_up, B.mixed16, D.d, b.su, D.sff, n);
        r_.share_x8(false);
        launch_swiglu16({b.sg, b.su, b.sa16, 0, n, D.sff}, st);
        r_.gemmq(F.moe.sh_down, b.sa16, D.sff, b.sho, D.d, n);
        const std::vector<int> used = r_.moe_group(ord, b, B.mixed16, D.d, D.ne);
        r_.moe_experts(ord, j, b, used);
        launch_kolibri_moe_sum({b.O, b.rowmap, b.sw, b.sho, B.y, n, D.d, D.ne}, st);
    }

    PrefillRun& r_;
    Mega& M;
    const PfDims& D;
    PfBufs& B;
    hipStream_t st;
    int C, n;
    int64_t pos0;
    const uint8_t* arena_end;
};

namespace {

class Kolibri1Prefill final : public PrefillSequence {
public:
    PfDims dims(const ModelBase& m, size_t n_feat_layers) const override {
        const Kolibri1Hparams& h = model_as<Kolibri1Model>(m).hp();
        PfDims D{};
        D.d = (int)h.d, D.ff = (int)h.expert_ff, D.sff = (int)h.shexp_ff;
        D.ne = (int)h.n_expert_used;
        D.max_e = expert_cap(h.n_expert);
        D.hcd = D.d;
        D.nh = (int)h.n_head, D.nkv = (int)h.n_head_kv, D.hd = (int)h.head_dim;
        D.eps = h.rms_eps, D.base = h.rope_base;
        D.nfeat = (int)n_feat_layers * D.d;
        D.in_row = D.d;
        return D;
    }
    bool fp8_default() const override { return true; }
    int short_layered_min() const override { return 640; }
    size_t phase_bytes(const ModelBase& m, const PfDims& D, int C, int64_t max_ctx) const override {
        const int dense_ff = (int)model_as<Kolibri1Model>(m).hp().dense_ff;
        return std::max(phase_area([&](Carve& p) { carve_kolibri_attn(p, D, C, max_ctx); }),
                        phase_area([&](Carve& p) { carve_kolibri_dense(p, dense_ff, C); }));
    }
    void carve_fixed(Carve&, const ModelBase&, const PfDims&, int, std::any*) const override {}
    void retarget_state(std::any& store, const std::function<void(float*&)>& retarget) const override {
        Kolibri1PfRes& r = Kolibri1PfRes::mut(store);
        for (_Float16*& p : r.ring) {
            if (!p) continue;
            float* fp = reinterpret_cast<float*>(p);
            retarget(fp);
            p = reinterpret_cast<_Float16*>(fp);
        }
        for (uint8_t*& p : r.blk_sum) {
            if (!p) continue;
            float* fp = reinterpret_cast<float*>(p);
            retarget(fp);
            p = reinterpret_cast<uint8_t*>(fp);
        }
        for (float*& p : r.raw_k0)
            if (p) retarget(p);
    }
    void dump_mtp(const std::any&, const PfDumpSink&) const override {}
    size_t wcache_bytes(const std::vector<PfLayer>& layers, const std::any& store, const MoeShape& h,
                        const WcSizer& w) const override {
        const Kolibri1PfRes& r = Kolibri1PfRes::of(store);
        size_t most = 0;
        for (size_t l = 0; l < layers.size(); l++) {
            const PfLayer& F = layers[l];
            size_t b = w.dense(F.attn.q) + w.out(F.attn.o);
            if (F.attn.k.w) b += w.dense(F.attn.k) + w.dense(F.attn.v);
            if (F.moe.router.w)
                b += w.moe(F.moe);
            else if (l < r.dense_gate.size() && r.dense_gate[l].w)
                b += w.dense(r.dense_gate[l]) + w.dense(r.dense_up[l]) + w.out(r.dense_down[l]);
            most = std::max(most, b);
        }
        (void)h;
        return most;
    }
    void each_arch_weight(const std::any& store, const std::function<void(const PfW&)>& fn) const override {
        const Kolibri1PfRes& r = Kolibri1PfRes::of(store);
        for (const PfW& w : r.dense_gate)
            if (w.w) fn(w);
        for (const PfW& w : r.dense_up)
            if (w.w) fn(w);
        for (const PfW& w : r.dense_down)
            if (w.w) fn(w);
    }
    void dump_layer(const std::any&, size_t, const PfDumpSink&) const override {}
    void dump_head(const std::any&, const PfDumpSink&) const override {}
    void layer(PrefillRun& run, uint32_t l, int j) const override {
        PrefillRun::Step<Kolibri1PrefillTag>(run).body(l, j);
    }
    void end_chunk(PrefillRun&) const override {}
    void resume(PrefillRun& run, uint32_t l) const override { PrefillRun::Step<Kolibri1PrefillTag>(run).resume(l); }
    void head_input(PrefillRun& run, int) const override { PrefillRun::Step<Kolibri1PrefillTag>(run).head_input(); }
    bool mtp_entries(PrefillRun&) const override { return false; }
};

}  // namespace

uint8_t* Kolibri1PfRes::ensure_pool_mask(size_t bytes, hipStream_t st) {
    if (pool_mask && pool_mask_bytes >= bytes) return pool_mask.get();
    if (pool_mask) {
        HIPCHECK(hipStreamSynchronize(st));
        pool_mask.reset();
        pool_mask_bytes = 0;
    }
    uint8_t* p = nullptr;
    HIPCHECK(trace::dev_malloc(&p, bytes));
    pool_mask = std::shared_ptr<uint8_t>(p, [](uint8_t* q) {
        if (q) (void)trace::dev_free(q);
    });
    pool_mask_bytes = bytes;
    return p;
}

Kolibri1PfRes& Kolibri1PfRes::reset(std::any& store, size_t n_layer) {
    Kolibri1PfRes& r = store.emplace<Kolibri1PfRes>();
    r.norm_attn.assign(n_layer, nullptr);
    r.post_attn.assign(n_layer, nullptr);
    r.norm_ffn.assign(n_layer, nullptr);
    r.post_ffn.assign(n_layer, nullptr);
    r.ring.assign(n_layer, nullptr);
    r.blk_sum.assign(n_layer, nullptr);
    r.raw_k0.assign(n_layer, nullptr);
    r.dense_gate.resize(n_layer);
    r.dense_up.resize(n_layer);
    r.dense_down.resize(n_layer);
    r.router_bias.assign(n_layer, nullptr);
    return r;
}

const PrefillSequence& kolibri1_prefill_sequence() {
    static const Kolibri1Prefill seq;
    return seq;
}

}  // namespace tona::gpu
