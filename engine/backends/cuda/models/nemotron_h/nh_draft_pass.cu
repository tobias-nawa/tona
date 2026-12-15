// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// NhDrafter passes: context injection of committed features, the draft block, and the head.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/models/nemotron_h/nh_draft.h"
#include "base/env.h"

namespace tona::cuda {

namespace {

constexpr int kHd = 128;

bool needs_q8(uint32_t type) { return type != 0 && type != 1 && type != 30; }

}  // namespace

void NhDrafter::set_step(int64_t pos) { kern::k_dr_set_step<<<1, 1, 0, st_>>>(step_.as<kern::DrStep>(), (int32_t)pos); }

void NhDrafter::quant(const float* x, int k, int nb) {
    kern::launch_quantize_q8(x, xq_.as<int8_t>(), meta_.as<kern::Q8Meta>(), k, nb, st_);
}

void NhDrafter::mv(const DevMat& m, const float* x, float* y, int nb, bool quantize) {
    kern::MatvecArgs a{};
    a.w = m.ptr();
    a.xq = xq_.as<int8_t>();
    a.meta = meta_.as<kern::Q8Meta>();
    a.xf = x;
    a.y = y;
    a.row_bytes = m.row_bytes;
    a.k = (int)m.k;
    a.out_rows = (int)m.out_rows;
    a.n_used = 1;
    a.nb = nb;
    a.x_div = 1;
    if (quantize && needs_q8(m.type)) quant(x, a.k, nb);
    kern::launch_matvec(m.type, a, st_);
}

void NhDrafter::encode_inject(int m) {
    if (!feat_.raw()) throw std::runtime_error("CUDA drafter: null feature buffer");
    const kern::DrStep* step = step_.as<kern::DrStep>();
    mv(fc_, feat_.as<float>(), dg_.as<float>(), m);
    kern::k_dr_norm<<<m, 256, 0, st_>>>({dg_.as<float>(), enc_norm_.as<float>(), dgn_.as<float>(),
                                         anchor_ring_.as<float>(), step, d_, m, ring_rows_, eps_, fc_scale_});
    for (const Layer& L : layers_) {
        mv(L.k, dgn_.as<float>(), kb_.as<float>(), m);
        mv(L.v, dgn_.as<float>(), vb_.as<float>(), m, !needs_q8(L.k.type));
        kern::DrQkArgs qa{nullptr,
                          nullptr,
                          kb_.as<float>(),
                          vb_.as<float>(),
                          L.k_norm.as<float>(),
                          L.Kc.as<__half>(),
                          L.Vc.as<__half>(),
                          step,
                          m,
                          nh_,
                          nkv_,
                          ring_,
                          m,
                          eps_,
                          rope_base_,
                          1.0f,
                          L.k_s,
                          L.v_s};
        kern::k_dr_qk<<<(m * nkv_ + 7) / 8, 256, 0, st_>>>(qa);
    }
}

void NhDrafter::encode_attention(const Layer& L) {
    const kern::DrStep* step = step_.as<kern::DrStep>();
    const int nb = block_;
    kern::k_dr_norm<<<nb, 256, 0, st_>>>(
        {x_.as<float>(), L.attn_norm.as<float>(), hn_.as<float>(), nullptr, step, d_, 0, 0, eps_, 1.0f});
    mv(L.attn_cp, hn_.as<float>(), dyn_.as<float>(), nb);
    const unsigned cb = (unsigned)((nb * d_ + 255) / 256);
    kern::k_dr_conv<<<cb, 256, 0, st_>>>(
        {hn_.as<float>(), dyn_.as<float>(), L.attn_base.as<float>(), h2_.as<float>(), d_, group_, nb, 0, false, 1.0f});
    mv(L.q, h2_.as<float>(), qb_.as<float>(), nb);
    mv(L.k, h2_.as<float>(), kb_.as<float>(), nb, !needs_q8(L.q.type));
    mv(L.v, h2_.as<float>(), vb_.as<float>(), nb, !needs_q8(L.q.type) && !needs_q8(L.k.type));
    kern::DrQkArgs qa{qb_.as<float>(),
                      L.q_norm.as<float>(),
                      kb_.as<float>(),
                      vb_.as<float>(),
                      L.k_norm.as<float>(),
                      L.Kc.as<__half>(),
                      L.Vc.as<__half>(),
                      step,
                      nb,
                      nh_,
                      nkv_,
                      ring_,
                      0,
                      eps_,
                      rope_base_,
                      L.q_s,
                      L.k_s,
                      L.v_s};
    kern::k_dr_qk<<<(nb * (nh_ + nkv_) + 7) / 8, 256, 0, st_>>>(qa);
    kern::DrAttnArgs aa{qb_.as<float>(),
                        L.Kc.as<__half>(),
                        L.Vc.as<__half>(),
                        L.sinks.as<float>(),
                        ob_.as<float>(),
                        step,
                        nb,
                        nh_,
                        nkv_,
                        swa_,
                        ring_,
                        1.0f / std::sqrt((float)kHd)};
    kern::k_dr_attn<<<dim3(nh_, nb), 256, (size_t)(ring_ + 8) * sizeof(float), st_>>>(aa);
    mv(L.o, ob_.as<float>(), ab_.as<float>(), nb);
    kern::k_dr_conv<<<cb, 256, 0, st_>>>(
        {ab_.as<float>(), dyn_.as<float>(), L.attn_base.as<float>(), x_.as<float>(), d_, group_, nb, 1, true, L.o_s});
}

void NhDrafter::encode_ffn(const Layer& L) {
    const kern::DrStep* step = step_.as<kern::DrStep>();
    const int nb = block_;
    const unsigned cb = (unsigned)((nb * d_ + 255) / 256);
    kern::k_dr_norm<<<nb, 256, 0, st_>>>(
        {x_.as<float>(), L.ffn_norm.as<float>(), hn_.as<float>(), nullptr, step, d_, 0, 0, eps_, 1.0f});
    mv(L.ffn_cp, hn_.as<float>(), dyn_.as<float>(), nb);
    kern::k_dr_conv<<<cb, 256, 0, st_>>>(
        {hn_.as<float>(), dyn_.as<float>(), L.ffn_base.as<float>(), h2_.as<float>(), d_, group_, nb, 0, false, 1.0f});
    mv(L.gate, h2_.as<float>(), fg_.as<float>(), nb);
    mv(L.up, h2_.as<float>(), fu_.as<float>(), nb, !needs_q8(L.gate.type));
    kern::k_dr_swiglu<<<(unsigned)((nb * ff_ + 255) / 256), 256, 0, st_>>>(
        {fg_.as<float>(), fu_.as<float>(), fa_.as<float>(), nb * ff_, L.g_s, L.u_s});
    mv(L.down, fa_.as<float>(), ab_.as<float>(), nb);
    kern::k_dr_conv<<<cb, 256, 0, st_>>>(
        {ab_.as<float>(), dyn_.as<float>(), L.ffn_base.as<float>(), x_.as<float>(), d_, group_, nb, 1, true, L.d_s});
}

void NhDrafter::encode_head() {
    const int nb = block_;
    kern::k_dr_norm<<<nb, 256, 0, st_>>>({x_.as<float>(), out_norm_.as<float>(), hid_.as<float>(), nullptr,
                                          step_.as<kern::DrStep>(), d_, 0, 0, eps_, 1.0f});
    mv(w_.output(), hid_.as<float>() + d_, log_.as<float>(), nb - 1);
    mark_next();
    kern::k_dr_anchor<<<(d_ + 255) / 256, 256, 0, st_>>>(anchor_ring_.as<float>(), step_.as<kern::DrStep>(), ring_rows_,
                                                         d_, anchor_.as<float>());
    lc_->enqueue(log_.as<float>(), hid_.as<float>() + d_, anchor_.as<float>(), st_,
                 stage_prof_ ? std::function<void()>([this] { mark_next(); }) : std::function<void()>());
}

void NhDrafter::mark(int i) {
    if (stage_prof_) cuda_check(cudaEventRecord(ev_[(size_t)i], st_), "drafter stage event");
}

void NhDrafter::mark_next() {
    if (stage_prof_) mark(stage_i_++);
}

void NhDrafter::encode_block() {
    stage_i_ = 0;
    mark_next();
    for (const Layer& L : layers_) {
        encode_attention(L);
        mark_next();
        encode_ffn(L);
        mark_next();
    }
    encode_head();
}

void NhDrafter::report_stages() {
    const size_t n = (size_t)stage_i_ - 1;
    if (stage_ms_.size() != n) stage_ms_.assign(n, 0.0), stage_n_ = 0;
    for (size_t i = 0; i < n; i++) {
        float ms = 0;
        cudaEventElapsedTime(&ms, ev_[i], ev_[i + 1]);
        stage_ms_[i] += ms;
    }
    if (++stage_n_ < 32) return;
    std::fprintf(stderr, "DRAFT_STAGES (ungraphed, ms per draft) layers attn/ffn:");
    for (size_t i = 0; i < n; i++) std::fprintf(stderr, " %.2f", stage_ms_[i] / stage_n_);
    std::fprintf(stderr, "\n");
    std::fill(stage_ms_.begin(), stage_ms_.end(), 0.0), stage_n_ = 0;
}

void NhDrafter::fetch_host() {
    const size_t n = (size_t)(block_ - 1);
    cuda_check(
        cudaMemcpyAsync(h_logits_.as<float>(), log_.raw(), n * vocab_ * sizeof(float), cudaMemcpyDeviceToHost, st_),
        "drafter logits d2h");
    cuda_check(cudaMemcpyAsync(h_hidden_.as<float>(), hid_.as<float>() + d_, n * d_ * sizeof(float),
                               cudaMemcpyDeviceToHost, st_),
               "drafter hidden d2h");
    cuda_check(
        cudaMemcpyAsync(h_anchor_.as<float>(), anchor_.raw(), (size_t)d_ * sizeof(float), cudaMemcpyDeviceToHost, st_),
        "drafter anchor d2h");
}

// TONA_DRAFT_PROF=1: mean wall time of the block drafts (injection, block, scorer, copies) every 32 drafts
void NhDrafter::draft(int m, const float* emb, int nb, int64_t pos) {
    static const bool prof = env::flag("TONA_DRAFT_PROF");
    const auto t0 = std::chrono::steady_clock::now();
    draft_impl(m, emb, nb, pos);
    if (!prof || !emb) return;
    static double sum = 0;
    static int n = 0;
    sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (++n == 32) std::fprintf(stderr, "DRAFT_PROF 32 drafts: %.2f ms each\n", sum / n), sum = 0, n = 0;
}

void NhDrafter::draft_impl(int m, const float* emb, int nb, int64_t pos) {
    if (m < 0 || m > kMaxRows || (emb && nb != block_)) throw std::runtime_error("CUDA drafter: bad draft arguments");
    if (emb && pos < 1) throw std::runtime_error("CUDA drafter: LiLiCorr needs a context before the block");
    if (m > 0) {
        set_step(pos);
        launch_or_capture_graph(g_inj_[m], st_, [&] { encode_inject(m); });
    }
    have_lat_ = false;
    if (emb) {
        cuda_check(cudaMemcpyAsync(x_.raw(), emb, (size_t)nb * d_ * sizeof(float), cudaMemcpyHostToDevice, st_),
                   "drafter emb h2d");
        set_step(pos);
        if (stage_prof_) {
            encode_block();
        } else {
            launch_or_capture_graph(g_blk_, st_, [&] { encode_block(); });
        }
        if (host_mode_) fetch_host();
    }
    cuda_check(cudaStreamSynchronize(st_), "drafter sync");
    if (emb && stage_prof_) report_stages();
    if (emb) lc_->fetch(lat_), have_lat_ = true;
}

void NhDrafter::inject_window(int64_t base, int rows) {
    const size_t stride = taps_.size() * (size_t)d_ * sizeof(float);
    for (int r0 = 0; r0 < rows; r0 += kMaxRows) {
        const int m = std::min(kMaxRows, rows - r0);
        cuda_check(cudaMemcpyAsync(feat_.raw(), win_.as<uint8_t>() + (size_t)r0 * stride, (size_t)m * stride,
                                   cudaMemcpyDeviceToDevice, st_),
                   "drafter window copy");
        set_step(base + r0 + m);
        launch_or_capture_graph(g_inj_[m], st_, [&] { encode_inject(m); });
    }
    cuda_check(cudaStreamSynchronize(st_), "drafter window sync");
}

}  // namespace tona::cuda
