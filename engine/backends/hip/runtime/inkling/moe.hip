// The routed experts of one visit in gpu::inkling::Forward. One token (decode): the router's picks run through matvec
// one expert after the other. A chunk: the tokens are grouped by expert and every expert's tokens go through one GEMM
// segment (gate and up, SITU, down), the weighted rows added back per token.
#include <algorithm>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/kernels/gemm/gemm.h"
#include "backends/hip/kernels/ops.h"
#include "backends/hip/runtime/inkling/forward.h"
#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/prof.h"

namespace tona::gpu::inkling {

// The experts of a decode or verify visit, chosen on the device: int8 inputs, one launch per tensor for all pairs
void Forward::moe_fast(const DevLayer& L) {
    const int d = (int)h_.d, ff = (int)h_.expert_ff, n = (int)h_.n_used, pairs = T_ * n;
    const DevExperts &gu = L.gate_up, &dn = L.down;
    const bool turbo = (decoding_ || verifying_) && (fuse_ & kFuseTurbo) && !tap_;
    prof_->mark("route");
    if (!ffn_q8_done_) quantize_q8(y_, (int64_t)T_ * d, {xq_, xm_}, st_);
    prof_->mark("quant1");
    if (T_ > 1) {
        if (!route_grouped_) {
            group_experts(idx_dev_, T_, n, (int)h_.n_expert, exp_grp_, st_);
            prof_->mark("exp_grp");
        }
        expert_mv_uniq(
            {gu.type, gu.base, gu.bytes, exp_grp_, pairs, gu.in, gu.rows, xq_, xm_, gu_, 2 * ff, T_, false, gu.ptrs},
            st_);
        prof_->mark("exp_gu");
        situ_q8({gu_, act_, ff, pairs, h_.situ_gate, h_.situ_up}, xq2_, xm2_, st_);
        prof_->mark("situ");
        expert_mv_uniq(
            {dn.type, dn.base, dn.bytes, exp_grp_, pairs, dn.in, dn.rows, xq2_, xm2_, eout_, d, T_, true, dn.ptrs},
            st_);
        prof_->mark("exp_dn");
        if (!turbo) {
            combine_rows({acc_, eout_, ident_dev_, w_dev_, T_, n, d}, st_);
            prof_->mark("combine");
        }
        return;
    }
    expert_mv({gu.type, gu.base, gu.bytes, idx_dev_, pairs, gu.in, gu.rows, xq_, xm_, 0, gu_, 2 * ff, 1, gu.ptrs}, st_);
    prof_->mark("exp_gu");
    if (turbo || T_ > 1) {
        situ_q8({gu_, act_, ff, pairs, h_.situ_gate, h_.situ_up}, xq2_, xm2_, st_);
        prof_->mark("situ");
    } else {
        situ({gu_, act_, ff, pairs, h_.situ_gate, h_.situ_up}, st_);
        prof_->mark("situ");
        quantize_q8(act_, (int64_t)pairs * ff, {xq2_, xm2_}, st_);
        prof_->mark("quant2");
    }
    expert_mv({dn.type, dn.base, dn.bytes, idx_dev_, pairs, dn.in, dn.rows, xq2_, xm2_, ff, eout_, d, 1, dn.ptrs}, st_);
    prof_->mark("exp_dn");
    if (!turbo) {
        combine_rows({acc_, eout_, ident_dev_, w_dev_, T_, n, d}, st_);
        prof_->mark("combine");
    }
}

namespace {

constexpr float kRouterEps = 1e-20f;  // eps of the weights' normalization (llama.cpp's inkling2 graph)

GemmQSeg segment(const _Float16* x, const DevExperts& w, int e, float* y, int rows) {
    return {x,
            w.expert_ptr(e),
            y,
            rows,
            (int32_t)w.rows,
            (int32_t)w.in,
            (int32_t)w.in,
            (int32_t)w.rows,
            type_row_bytes(w.type, w.in)};
}

struct PairPins {
    const int32_t* idx;
    const float* wt;
    int32_t* tok;
    float* w;
    int32_t* pair;
};

std::vector<int> group_expert_pairs(PairPins p, int T, int n, int E) {
    const int pairs = T * n;
    std::vector<int> first(E + 1, 0), fill(E, 0);
    for (int i = 0; i < pairs; i++) first[p.idx[i] + 1]++;
    for (int e = 0; e < E; e++) first[e + 1] += first[e];
    for (int t = 0; t < T; t++)
        for (int i = 0; i < n; i++) {
            const int e = p.idx[t * n + i], at = first[e] + fill[e]++;
            p.tok[at] = t, p.w[at] = p.wt[t * n + i], p.pair[t * n + i] = at;
        }
    return first;
}

std::vector<GemmQSeg> build_segments(const std::vector<int>& first, const _Float16* x, int x_stride,
                                     const DevExperts& w, float* y, int y_stride) {
    std::vector<GemmQSeg> segs;
    const int E = (int)first.size() - 1;
    for (int e = 0; e < E; e++) {
        const int rows = first[e + 1] - first[e];
        if (rows == 0) continue;
        segs.push_back(segment(x + (size_t)first[e] * x_stride, w, e, y + (size_t)first[e] * y_stride, rows));
    }
    return segs;
}

}  // namespace

void Forward::moe_decode(const DevLayer& L) {
    const int d = (int)h_.d, ff = (int)h_.expert_ff, n = (int)h_.n_used;
    std::vector<int32_t> idx(n);
    std::vector<float> wt(n);
    HIPCHECK(hipMemcpy(idx.data(), idx_dev_, n * sizeof(int32_t), hipMemcpyDeviceToHost));
    HIPCHECK(hipMemcpy(wt.data(), w_dev_, n * sizeof(float), hipMemcpyDeviceToHost));
    HIPCHECK(hipMemset(acc_, 0, d * sizeof(float)));
    for (int i = 0; i < n; i++) {
        mv(L.gate_up.expert(idx[i]), y_, gu_);
        situ({gu_, act_, ff, 1, h_.situ_gate, h_.situ_up}, st_);
        mv(L.down.expert(idx[i]), act_, eout_);
        ops::axpy(acc_, eout_, wt[i], d);
    }
}

// Pairs (token, expert) sorted by expert; the segments of the gate-up and the down GEMM follow the same order
void Forward::moe_batch(const DevLayer& L) {
    const int d = (int)h_.d, ff = (int)h_.expert_ff, n = (int)h_.n_used, E = (int)h_.n_expert, T = T_;
    const int pairs = T * n;
    HIPCHECK(hipMemcpyAsync(moe_idx_pin_, idx_dev_, pairs * sizeof(int32_t), hipMemcpyDeviceToHost, st_));
    HIPCHECK(hipMemcpyAsync(moe_wt_pin_, w_dev_, pairs * sizeof(float), hipMemcpyDeviceToHost, st_));
    HIPCHECK(hipStreamSynchronize(st_));
    const std::vector<int> first =
        group_expert_pairs({moe_idx_pin_, moe_wt_pin_, moe_tok_pin_, moe_w_pin_, moe_pair_pin_}, T, n, E);
    HIPCHECK(hipMemcpyAsync(tok_dev_, moe_tok_pin_, pairs * sizeof(int32_t), hipMemcpyHostToDevice, st_));
    HIPCHECK(hipMemcpyAsync(pair_dev_, moe_pair_pin_, pairs * sizeof(int32_t), hipMemcpyHostToDevice, st_));
    HIPCHECK(hipMemcpyAsync(wt_dev_, moe_w_pin_, pairs * sizeof(float), hipMemcpyHostToDevice, st_));
    gather_f16(y_, tok_dev_, xg_, pairs, d, st_);
    const std::vector<GemmQSeg> gate = build_segments(first, xg_, d, L.gate_up, gu_, 2 * ff);
    gemm_q(L.gate_up.type, gate.data(), (int)gate.size(), st_);
    situ_f16({gu_, nullptr, ff, pairs, h_.situ_gate, h_.situ_up}, xg_, st_);
    const std::vector<GemmQSeg> down = build_segments(first, xg_, ff, L.down, eout_, d);
    gemm_q(L.down.type, down.data(), (int)down.size(), st_);
    combine_rows({acc_, eout_, pair_dev_, wt_dev_, T, n, d}, st_);
}

// Router and top-k on the device, the picked experts through the path of the call's width
void Forward::moe(const DevLayer& L, uint32_t slot) {
    const int n = (int)h_.n_used;
    route_grouped_ = false;
    mm(L.router, y_, router_);
    prof_->mark("mv_router");
    const Route r{router_, L.router_bias, idx_dev_, w_dev_, (int)h_.n_expert, n, T_, kRouterEps, h_.expert_scale};
    const bool fuse_rg = (decoding_ || verifying_) && (fuse_ & kFuseTurbo) && !tap_ && T_ > 1;
    if (fuse_rg) {
        route_group(r, exp_grp_, st_);
        route_grouped_ = true;
    } else {
        route(r, st_);
    }
    if (tap_) {
        std::vector<int32_t> idx(T_ * n);
        HIPCHECK(hipMemcpy(idx.data(), idx_dev_, idx.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        tap_("experts", slot, std::vector<float>(idx.end() - n, idx.end()));
    }
    if (decoding_ || (fast_ && T_ <= kVerify && !tap_))
        moe_fast(L);
    else if (T_ == 1)
        moe_decode(L);
    else
        moe_batch(L);
}

// Last layer in prefill without logits: only the last (conv - 1) tokens feed hist_f for the next token
void Forward::layer_ffn_tail(uint32_t slot, const DevLayer& L) {
    const int d = (int)h_.d, tail = (int)h_.conv - 1, first = T_ - tail, saved = T_;
    const int64_t bs = (int64_t)12 * d;
    T_ = tail;
    depth_mix({blocks_ + first * bs, ffn_inp_ + (size_t)first * d, L.ffn_res_query, y_, (int)nb_, 1, d, tail, bs}, st_);
    rms_rows({y_, L.ffn_norm, y_, tail, d, h_.rms_eps}, st_);
    moe(L, slot);
    short_conv({slots_[slot].hist_f, acc_, L.ffn_post_conv, nullptr, f_, d, (int)h_.conv, 1, tail}, st_);
    T_ = saved;
}

}  // namespace tona::gpu::inkling
