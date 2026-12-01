// The routed experts of one visit in gpu::inkling::Forward. One token (decode): the router's picks run through matvec
// one expert after the other. A chunk: the tokens are grouped by expert and every expert's tokens go through one GEMM
// segment (gate and up, SITU, down), the weighted rows added back per token.
#include <algorithm>

#include "backend/env.h"
#include "gpu/forward_util.h"
#include "gpu/gemm.h"
#include "gpu/inkling/forward.h"
#include "gpu/inkling/kernels.h"
#include "gpu/inkling/prof.h"
#include "gpu/ops.h"

namespace tona::gpu::inkling {

// The experts of a decode visit, chosen on the device: int8 inputs, one launch per tensor for all picked experts
void Forward::moe_fast(const DevLayer& L) {
    const int d = (int)h_.d, ff = (int)h_.expert_ff, n = (int)h_.n_used;
    const DevExperts &gu = L.gate_up, &dn = L.down;
    prof_->mark("route");
    // TONA_INKLING_Q8=0: f32 activations into the experts (the rounding to int8 off), for the quality check of the int8
    // path
    static const bool q8 = env::integer("TONA_INKLING_Q8", 1) != 0;
    if (q8) quantize_q8(y_, d, {xq_, xm_}, st_);
    prof_->mark("quant1");
    expert_mv({gu.type, gu.base, gu.bytes, idx_dev_, n, gu.in, gu.rows, xq_, xm_, 0, gu_, 2 * ff, q8 ? nullptr : y_},
              st_);
    prof_->mark("exp_gu");
    situ({gu_, act_, ff, n, h_.situ_gate, h_.situ_up}, st_);
    prof_->mark("situ");
    if (q8) quantize_q8(act_, (int64_t)n * ff, {xq2_, xm2_}, st_);
    prof_->mark("quant2");
    expert_mv({dn.type, dn.base, dn.bytes, idx_dev_, n, dn.in, dn.rows, xq2_, xm2_, ff, eout_, d, q8 ? nullptr : act_},
              st_);
    prof_->mark("exp_dn");
    combine_rows({acc_, eout_, ident_dev_, w_dev_, 1, n, d}, st_);
    prof_->mark("combine");
}

namespace {

constexpr float kRouterEps = 1e-20f;  // eps of the weights' normalization (llama.cpp's inkling2 graph)

GemmQSeg segment(const _Float16* x, const DevExperts& w, int e, float* y, int rows) {
    return {x,
            w.base + (size_t)e * w.bytes,
            y,
            rows,
            (int32_t)w.rows,
            (int32_t)w.in,
            (int32_t)w.in,
            (int32_t)w.rows,
            type_row_bytes(w.type, w.in)};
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

namespace {

// The pairs (token, expert) in the order of the experts: first[e] is where expert e starts, tok and w the token and the
// weight of each sorted pair, pair[t * n + i] the sorted place of the i-th pick of token t
struct Grouping {
    std::vector<int> first;
    std::vector<int32_t> tok, pair;
    std::vector<float> w;
};

Grouping group_by_expert(const std::vector<int32_t>& idx, const std::vector<float>& wt, int T, int n, int E) {
    Grouping g{std::vector<int>(E + 1, 0), std::vector<int32_t>(T * n), std::vector<int32_t>(T * n),
               std::vector<float>(T * n)};
    std::vector<int> fill(E, 0);
    for (int32_t e : idx) g.first[e + 1]++;
    for (int e = 0; e < E; e++) g.first[e + 1] += g.first[e];
    for (int t = 0; t < T; t++)
        for (int i = 0; i < n; i++) {
            const int e = idx[t * n + i], at = g.first[e] + fill[e]++;
            g.tok[at] = t, g.w[at] = wt[t * n + i], g.pair[t * n + i] = at;
        }
    return g;
}

}  // namespace

// Pairs (token, expert) sorted by expert; the segments of the gate-up and the down GEMM follow the same order
void Forward::moe_batch(const DevLayer& L) {
    const int d = (int)h_.d, ff = (int)h_.expert_ff, n = (int)h_.n_used, E = (int)h_.n_expert, T = T_;
    std::vector<int32_t> idx(T * n);
    std::vector<float> wt(T * n);
    HIPCHECK(hipMemcpy(idx.data(), idx_dev_, idx.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
    HIPCHECK(hipMemcpy(wt.data(), w_dev_, wt.size() * sizeof(float), hipMemcpyDeviceToHost));
    const Grouping g = group_by_expert(idx, wt, T, n, E);
    const std::vector<int>& first = g.first;
    HIPCHECK(hipMemcpy(tok_dev_, g.tok.data(), g.tok.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIPCHECK(hipMemcpy(pair_dev_, g.pair.data(), g.pair.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIPCHECK(hipMemcpy(wt_dev_, g.w.data(), g.w.size() * sizeof(float), hipMemcpyHostToDevice));
    const int pairs = T * n;
    gather_f16(y_, tok_dev_, xg_, pairs, d, st_);
    std::vector<GemmQSeg> gate, down;
    for (int e = 0; e < E; e++) {
        const int rows = first[e + 1] - first[e];
        if (rows == 0) continue;
        gate.push_back(segment(xg_ + (size_t)first[e] * d, L.gate_up, e, gu_ + (size_t)first[e] * 2 * ff, rows));
    }
    gemm_q(L.gate_up.type, gate.data(), (int)gate.size(), st_);
    situ({gu_, act_, ff, pairs, h_.situ_gate, h_.situ_up}, st_);
    to_f16(act_, xg_, pairs * ff, st_);
    for (int e = 0; e < E; e++) {
        const int rows = first[e + 1] - first[e];
        if (rows == 0) continue;
        down.push_back(segment(xg_ + (size_t)first[e] * ff, L.down, e, eout_ + (size_t)first[e] * d, rows));
    }
    gemm_q(L.down.type, down.data(), (int)down.size(), st_);
    combine_rows({acc_, eout_, pair_dev_, wt_dev_, T, n, d}, st_);
}

// Router and top-k on the device, the picked experts through the path of the call's width
void Forward::moe(const DevLayer& L, uint32_t slot) {
    const int n = (int)h_.n_used;
    mm(L.router, y_, router_);
    prof_->mark("mv_router");
    route({router_, L.router_bias, idx_dev_, w_dev_, (int)h_.n_expert, n, T_, kRouterEps, h_.expert_scale}, st_);
    if (tap_) {
        std::vector<int32_t> idx(T_ * n);
        HIPCHECK(hipMemcpy(idx.data(), idx_dev_, idx.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        tap_("experts", slot, std::vector<float>(idx.end() - n, idx.end()));
    }
    if (decoding_)
        moe_fast(L);
    else if (T_ == 1)
        moe_decode(L);
    else
        moe_batch(L);
}

}  // namespace tona::gpu::inkling
