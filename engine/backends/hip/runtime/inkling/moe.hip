// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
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
        group_experts(idx_dev_, T_, n, (int)h_.n_expert, exp_grp_, st_);
        prof_->mark("exp_grp");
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

std::vector<GemmQSeg> build_segments(const int32_t* first, int E, const _Float16* x, const DevExperts& w, float* y) {
    std::vector<GemmQSeg> segs;
    segs.reserve(E);
    for (int e = 0; e < E; e++) {
        const int rows = first[e + 1] - first[e];
        if (rows == 0) continue;
        segs.push_back(segment(x + (size_t)first[e] * w.in, w, e, y + (size_t)first[e] * w.rows, rows));
    }
    return segs;
}

void run_partitioned_gemm(uint32_t type, const std::vector<GemmQSeg>& segs, hipStream_t st) {
    std::vector<GemmQSeg> hi, lo;
    hi.reserve(segs.size());
    lo.reserve(segs.size());
    for (const GemmQSeg& s : segs) (s.t >= 96 ? hi : lo).push_back(s);
    if (!hi.empty()) gemm_q(type, hi.data(), (int)hi.size(), st);
    if (!lo.empty()) gemm_q(type, lo.data(), (int)lo.size(), st);
}

}  // namespace

void Forward::moe_decode(const DevLayer& L) {
    const int d = (int)h_.d, ff = (int)h_.expert_ff, n = (int)h_.n_used, T = T_;
    std::vector<int32_t> idx((size_t)T * n);
    std::vector<float> wt((size_t)T * n);
    HIPCHECK(hipMemcpy(idx.data(), idx_dev_, idx.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
    HIPCHECK(hipMemcpy(wt.data(), w_dev_, wt.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIPCHECK(hipMemsetAsync(acc_, 0, (size_t)T * d * sizeof(float), st_));
    for (int t = 0; t < T; t++) {
        float* const acc_t = acc_ + (size_t)t * d;
        const float* const y_t = y_ + (size_t)t * d;
        for (int i = 0; i < n; i++) {
            const size_t p = (size_t)t * n + i;
            mv(L.gate_up.expert(idx[p]), y_t, gu_);
            situ({gu_, act_, ff, 1, h_.situ_gate, h_.situ_up}, st_);
            mv(L.down.expert(idx[p]), act_, eout_);
            ops::axpy(acc_t, eout_, wt[p], d, st_);
        }
    }
}

// Pairs (token, expert) sorted by expert on the device; only the (E + 1) prefix offsets come back while gather_f16 runs
void Forward::moe_batch(const DevLayer& L) {
    const int d = (int)h_.d, ff = (int)h_.expert_ff, n = (int)h_.n_used, E = (int)h_.n_expert, T = T_;
    const int pairs = T * n;
    moe_scatter({idx_dev_, w_dev_, moe_off_dev_, moe_fill_dev_, tok_dev_, pair_dev_, wt_dev_, T, n, E}, st_);
    HIPCHECK(hipMemcpyAsync(moe_off_pin_, moe_off_dev_, (size_t)(E + 1) * sizeof(int32_t), hipMemcpyDeviceToHost, st_));
    HIPCHECK(hipEventRecord(moe_ev_, st_));
    gather_f16(y_, tok_dev_, xg_, pairs, d, st_);
    HIPCHECK(hipEventSynchronize(moe_ev_));
    reads_.note_wide((int)(&L - w_.layers.data()), moe_off_pin_);
    const std::vector<GemmQSeg> gate = build_segments(moe_off_pin_, E, xg_, L.gate_up, gu_);
    const std::vector<GemmQSeg> down = build_segments(moe_off_pin_, E, xg_, L.down, eout_);
    run_partitioned_gemm(L.gate_up.type, gate, st_);
    situ_f16({gu_, nullptr, ff, pairs, h_.situ_gate, h_.situ_up}, xg_, st_);
    run_partitioned_gemm(L.down.type, down, st_);
    combine_rows({acc_, eout_, pair_dev_, wt_dev_, T, n, d}, st_);
    prof_->mark("moe_batch");
}

// Router and top-k on the device, the picked experts through the path of the call's width
void Forward::moe(const DevLayer& L, uint32_t slot) {
    const int n = (int)h_.n_used;
    mm(L.router, y_, router_);
    prof_->mark("mv_router");
    route({router_, L.router_bias, idx_dev_, w_dev_, (int)h_.n_expert, n, T_, kRouterEps, h_.expert_scale,
           picks_.row((int)slot) ? picks_.row((int)slot) : reads_.row((int)(&L - w_.layers.data()))},
          st_);
    if (expert_tap_) {
        HIPCHECK(hipStreamSynchronize(st_));
        std::vector<int32_t> idx(T_ * n);
        HIPCHECK(hipMemcpy(idx.data(), idx_dev_, idx.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        expert_tap_(idx.data() + (size_t)(T_ - 1) * n, n);
    }
    if (tap_) {
        std::vector<int32_t> idx(T_ * n);
        HIPCHECK(hipMemcpy(idx.data(), idx_dev_, idx.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        tap_("experts", slot, std::vector<float>(idx.end() - n, idx.end()));
    }
    if (fast_ && (decoding_ || (T_ <= kVerify && !tap_)))
        moe_fast(L);
    else if (T_ == 1 || !quantize_q8_len_supported(h_.d) || !quantize_q8_len_supported(h_.expert_ff))
        moe_decode(L);
    else
        moe_batch(L);
}

}  // namespace tona::gpu::inkling
