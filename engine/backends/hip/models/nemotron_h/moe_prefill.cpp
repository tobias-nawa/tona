// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The latent MoE of Bolt in the prefill, around the shared streaming of the experts (prefill_moe_run.cpp): the router
// on the full-width input chooses by sigmoid with a selection bias, the experts work on lat_down(x) in the latent space
// (ungated, squared ReLU), their weighted sum goes through lat_up, and the shared expert (full width, no gate) is
// added. The decode counterpart is moe.cpp and mega_op_moe_latent.h; the oracle is NemotronHOracle::moe.
#include <cstdint>

#include "backends/hip/kernels/matvec/matvec_host.h"
#include "backends/hip/kernels/prefill_check.h"
#include "backends/hip/kernels/prefill_res.h"
#include "backends/hip/kernels/prefill_run.h"
#include "backends/hip/models/nemotron_h/prefill_moe_latent.h"
#include "backends/hip/models/nemotron_h/prefill_route_sig.h"
#include "backends/hip/runtime/mega_util.h"
#include "backends/hip/runtime/pin/expert_parts.h"
#include "base/env.h"

namespace tona::gpu {

// up, relu(.)^2, down for the experts of one batch: weights are read in their format and unpacked in the LDS like the
// gated path's. Rows of the experts: in values (d or latent), ff in the middle, out values (the latent width again).
void PrefillRun::run_batch_ungated(uint32_t l, const MoeBufs& b, const std::vector<int>& used, const BatchPlan& bp,
                                   const ExpertBatch& eb) {
    const MoeWeights& S = M.moe_.moe_weights(l);
    const int in = (int)S.up_exps->dims[0], ff = (int)S.up_exps->dims[1], out = (int)S.down_exps->dims[1];
    const int m = eb.m;
    const int32_t* cnt = M.pf_hostc_;
    const int32_t* off = M.pf_hostc_ + route_off_word(D.max_e);
    const int64_t rbu = row_bytes_of(S.up_exps->type, in), rbd = row_bytes_of(S.down_exps->type, ff);
    GemmQSeg su[MB], sd[MB];
    for (int s = 0; s < m; s++) {
        const int e = used[bp.b0 + s];
        su[s] = {b.xg + (size_t)off[e] * in, eb.wu[s], b.U + (size_t)off[e] * ff, cnt[e], ff, in, in, ff, rbu};
        sd[s] = {b.A16 + (size_t)off[e] * ff, eb.wd[s], b.O + (size_t)off[e] * out, cnt[e], out, ff, ff, out, rbd};
    }
    gemm_q(S.up_exps->type, su, m, st);
    const int e0 = used[bp.b0], e1 = used[bp.b0 + m - 1];
    const int64_t r0 = off[e0], rows = off[e1] + cnt[e1] - r0;
    launch_relu2_16({b.U, b.A16, r0, rows, ff}, st);
    gemm_q(S.down_exps->type, sd, m, st);
}

// Layered ungated MoE (Bolt): all experts of layer l are already resident in VRAM (cache slots or layer buffer l & 1),
// so skip staging-buffer slicing and per-batch events, partition by T >= 96 for TT = 128 vs TT = 64, and fuse ReLU^2.
void PrefillRun::moe_experts_layered_ungated(uint32_t l, const MoeBufs& b, const std::vector<int>& used) {
    if (used.empty()) return;
    const MoeWeights& S = M.moe_.moe_weights(l);
    const LayerCache& LC = M.cache_[l];
    const int in = (int)S.up_exps->dims[0], ff = (int)S.up_exps->dims[1], out = (int)S.down_exps->dims[1];
    const int32_t* cnt = M.pf_hostc_;
    const int32_t* off = M.pf_hostc_ + route_off_word(D.max_e);
    const int64_t rbu = row_bytes_of(S.up_exps->type, in), rbd = row_bytes_of(S.down_exps->type, ff);
    static const int wide_thr = (int)tona::env::integer("TONA_GEMMQ_T128_MIN", 96);
    std::vector<GemmQSeg> up_w, up_n, dn_w, dn_n;
    for (int e : used) {
        const uint8_t* w = res[l & 1][e];
        const GemmQSeg su{
            b.xg + (size_t)off[e] * in, w + LC.off_up, b.U + (size_t)off[e] * ff, cnt[e], ff, in, in, ff, rbu};
        const GemmQSeg sd{
            b.A16 + (size_t)off[e] * ff, w + LC.off_down, b.O + (size_t)off[e] * out, cnt[e], out, ff, ff, out, rbd};
        const bool wide = wide_thr > 0 && cnt[e] >= wide_thr;
        (wide ? up_w : up_n).push_back(su);
        (wide ? dn_w : dn_n).push_back(sd);
    }
    auto run_segs = [&](uint32_t ty, const std::vector<GemmQSeg>& v) {
        if (!v.empty()) gemm_q(ty, v.data(), (int)v.size(), st);
    };
    run_segs(S.up_exps->type, up_w);
    run_segs(S.up_exps->type, up_n);
    const int last_e = used.back();
    const int64_t total_rows = (int64_t)off[last_e] + cnt[last_e];
    if (total_rows > 0) launch_relu2_16({b.U, b.A16, 0, total_rows, ff}, st);
    run_segs(S.down_exps->type, dn_w);
    run_segs(S.down_exps->type, dn_n);
}

// Router and the shared expert's first half while the CPU reads the counts; returns the latent input in b.A16 (f16)
// The buffers are the shared MoE phase's: G (float) holds lat_down(x) before it becomes f16 in A16 (rows of the experts
// are written to A16 only after the scatter has read it, in stream order).
void PrefillRun::moe_latent(uint32_t l, int j) {
    const MoeBufs b = moe_buffers();
    const PfMoe& F = M.pf_[M.moe_.moe_block(l)].moe;
    // ne from the model, not from cache_[l]: the layered prefill resets the LayerCache of a layer whose
    // slots it borrows (n_used 0), and the scatter of every job past the first chunk launched zero blocks
    const int d = D.d, sff = D.sff, E = (int)M.experts_.experts(l);
    const int ne = (int)M.moe_.expert_used(l);
    const int lat = (int)F.lat_down.rows;
    if (!F.lat_down.w || !F.lat_up.w || lat <= 0 || lat > D.lat)
        throw std::runtime_error("gpu::Mega: nemotron_h prefill latent projection missing or exceeds buffer width");
    gemmq_f16(F.router, B.mixed16, d, b.rl, E, n);
    HIPCHECK(hipMemsetAsync(b.cnt_d, 0, route_count_words(D.max_e) * sizeof(int32_t), st));
    launch_route_sig({b.rl, F.router_bias, b.sel, b.sw, b.cnt_d, n, E, ne, route_nan_word(D.max_e), F.route_scale}, st);
    HIPCHECK(hipMemcpyAsync(M.pf_hostc_, b.cnt_d, E * sizeof(int32_t), hipMemcpyDeviceToHost, st));
    HIPCHECK(hipMemcpyAsync(M.pf_hostc_ + route_nan_word(D.max_e), b.cnt_d + route_nan_word(D.max_e), sizeof(int32_t),
                            hipMemcpyDeviceToHost, st));
    route_finish(b, E);
    share_x8(true);
    gemmq(F.sh_up, B.mixed16, d, b.su, sff, n);
    gemmq(F.lat_down, B.mixed16, d, b.G, lat, n);
    share_x8(false);
    launch_relu2_16({b.su, b.sa16, 0, n, sff}, st);
    gemmq(F.sh_down, b.sa16, sff, b.sho, d, n);
    launch_f32_to_f16(b.G, b.A16, (int64_t)n * lat, st);
    const std::vector<int> used = moe_group(l, b, b.A16, lat, ne);
    moe_experts(l, j, b, used);
    if (flags_.check) moe_check(l, b, 2, ne);  // the rowmap must survive the expert GEMMs
    // The sum in the latent space (f16, in xg: the experts are done with it), back to the full width, plus the shared
    // expert
    launch_moe_sum_latent({b.O, b.rowmap, b.sw, b.xg, n, lat, ne}, st);
    static const bool out_fp8 = env::integer("TONA_BOLT_OUT_FP8", 1) != 0;
    if (out_fp8)
        gemmq(F.lat_up, b.xg, lat, B.y, d, n);
    else
        gemmq_out(F.lat_up, b.xg, lat, B.y, d, n);
    launch_add_into(B.y, b.sho, (int64_t)n * d, st);
}

void PrefillRun::moe_latent_res_norm(uint32_t l, int j, const float* norm_w, _Float16* xn) {
    const MoeBufs b = moe_buffers();
    const PfMoe& F = M.pf_[M.moe_.moe_block(l)].moe;
    const int d = D.d, sff = D.sff, E = (int)M.experts_.experts(l);
    const int ne = (int)M.moe_.expert_used(l);
    const int lat = (int)F.lat_down.rows;
    if (!F.lat_down.w || !F.lat_up.w || lat <= 0 || lat > D.lat)
        throw std::runtime_error("gpu::Mega: nemotron_h prefill latent projection missing or exceeds buffer width");
    gemmq_f16(F.router, B.mixed16, d, b.rl, E, n);
    HIPCHECK(hipMemsetAsync(b.cnt_d, 0, route_count_words(D.max_e) * sizeof(int32_t), st));
    launch_route_sig({b.rl, F.router_bias, b.sel, b.sw, b.cnt_d, n, E, ne, route_nan_word(D.max_e), F.route_scale}, st);
    HIPCHECK(hipMemcpyAsync(M.pf_hostc_, b.cnt_d, E * sizeof(int32_t), hipMemcpyDeviceToHost, st));
    HIPCHECK(hipMemcpyAsync(M.pf_hostc_ + route_nan_word(D.max_e), b.cnt_d + route_nan_word(D.max_e), sizeof(int32_t),
                            hipMemcpyDeviceToHost, st));
    route_finish(b, E);
    share_x8(true);
    gemmq(F.sh_up, B.mixed16, d, b.su, sff, n);
    gemmq(F.lat_down, B.mixed16, d, b.G, lat, n);
    share_x8(false);
    launch_relu2_16({b.su, b.sa16, 0, n, sff}, st);
    gemmq(F.sh_down, b.sa16, sff, b.sho, d, n);
    launch_f32_to_f16(b.G, b.A16, (int64_t)n * lat, st);
    const std::vector<int> used = moe_group(l, b, b.A16, lat, ne);
    moe_experts(l, j, b, used);
    if (flags_.check) moe_check(l, b, 2, ne);
    launch_moe_sum_latent({b.O, b.rowmap, b.sw, b.xg, n, lat, ne}, st);
    static const bool out_fp8 = env::integer("TONA_BOLT_OUT_FP8", 1) != 0;
    if (out_fp8)
        gemmq(F.lat_up, b.xg, lat, B.y, d, n);
    else
        gemmq_out(F.lat_up, b.xg, lat, B.y, d, n);
    launch_res_norm16({B.R, B.y, norm_w, xn, d, D.eps, b.sho}, n, st);
}

}  // namespace tona::gpu
