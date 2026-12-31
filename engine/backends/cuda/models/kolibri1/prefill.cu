// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Batched Tensor-Core prefill engine for Kolibri 1.1 (kolibri1) on CUDA.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "backends/cuda/kernels/prefill_ops.h"
#include "backends/cuda/models/kolibri1/prefill.h"
#include "backends/cuda/models/kolibri1/prefill_attn.h"
#include "backends/cuda/token_check.h"
#include "base/env.h"
#include "core/host_logits.h"

namespace tona::cuda::kolibri {

namespace {

constexpr int kStageBatch = 16;
constexpr int kNllSub = 16;
constexpr size_t kScoreBufCap = 32ull * 1024 * 1024;

size_t alloc_d(DevBuf& b, size_t bytes) {
    b.alloc(bytes);
    return b.bytes();
}

static __global__ void k_set_step_pos(kern::StepParams* sp, int pos, int nb) {
    if (threadIdx.x == 0) {
        sp->pos = pos;
        sp->nb = nb;
    }
}

}  // namespace

KolibriPrefillEngine::KolibriPrefillEngine(const DeviceInfo& dev, const KolibriWeights& w, const Kolibri1Hparams& h,
                                           const KolibriSeqLayout& layout, int64_t max_ctx)
    : w_(w), h_(h), layout_(layout), max_ctx_(max_ctx) {
    (void)dev;
    chunk_ = static_cast<int>(std::clamp<int64_t>(env::integer("TONA_PREFILL_CHUNK", 1024), 64, 1024));
    dense_sub_ = std::min(chunk_, 256);
    const size_t row_bytes = static_cast<size_t>(std::max<int64_t>(1, max_ctx_)) * sizeof(float);
    score_batch_ = std::clamp(static_cast<int>(kScoreBufCap / row_bytes), 1, chunk_);
    alloc_workspace();
}

KolibriPrefillEngine::~KolibriPrefillEngine() { (void)cudaStreamSynchronize(copy_stream_.get()); }

void KolibriPrefillEngine::alloc_workspace() {
    const size_t C = static_cast<size_t>(chunk_);
    const size_t d = h_.d;
    const size_t aq = static_cast<size_t>(h_.n_head) * h_.head_dim;
    const size_t akv = static_cast<size_t>(h_.n_head_kv) * h_.head_dim;
    const size_t x_w = std::max({d, aq, static_cast<size_t>(h_.dense_ff), static_cast<size_t>(h_.shexp_ff)});
    const size_t max_w_elems = kolibri_prefill_max_w_elems(h_);
    const size_t sb = static_cast<size_t>(score_batch_);
    const size_t nu = C * h_.n_expert_used;
    const size_t ffn_elems =
        std::max(static_cast<size_t>(dense_sub_) * h_.dense_ff, C * static_cast<size_t>(h_.shexp_ff));

    dev_bytes_ = 0;
    dev_bytes_ += alloc_d(toks_, C * sizeof(int32_t));
    dev_bytes_ += alloc_d(inv_freq_, 64 * sizeof(double));
    k_kolibri_init_inv_freq<<<1, 64, 0, copy_stream_.get()>>>(inv_freq_.as<double>(), h_.rope_base);
    copy_stream_.sync();
    dev_bytes_ += alloc_d(r_, C * d * sizeof(float));
    dev_bytes_ += alloc_d(y_, C * d * sizeof(float));
    dev_bytes_ += alloc_d(x16_, C * x_w * sizeof(__half));
    dev_bytes_ += alloc_d(w_sc_, max_w_elems * sizeof(__half));
    dev_bytes_ += alloc_d(q_, std::max(C * aq * sizeof(float), ffn_elems * sizeof(__half)));
    dev_bytes_ += alloc_d(k_, C * akv * sizeof(float));
    dev_bytes_ += alloc_d(v_, C * akv * sizeof(float));
    dev_bytes_ += alloc_d(pf_k_, (C + h_.window) * akv * sizeof(__half));
    dev_bytes_ += alloc_d(pf_v_, (C + h_.window) * akv * sizeof(__half));
    dev_bytes_ += alloc_d(pf_k0_, C * h_.head_dim * sizeof(float));
    dev_bytes_ += alloc_d(q_route_, sb * kKolibriRouteMax * kNvfp4HeadBytes);
    dev_bytes_ += alloc_d(pool_mask_, C * static_cast<size_t>(layout_.max_blk));
    dev_bytes_ += alloc_d(scores_, sb * static_cast<size_t>(max_ctx_) * sizeof(float));
    dev_bytes_ += alloc_d(cells_, C * kKolibriMaxCells * sizeof(int32_t));
    dev_bytes_ += alloc_d(n_cells_, C * sizeof(int32_t));
    dev_bytes_ += alloc_d(step_, sizeof(kern::StepParams));
    dev_bytes_ += alloc_d(dg_, ffn_elems * sizeof(float));
    dev_bytes_ += alloc_d(du_, ffn_elems * sizeof(float));
    dev_bytes_ += alloc_d(router_logits_, C * h_.n_expert * sizeof(float));
    dev_bytes_ += alloc_d(exp_ids_, nu * sizeof(int));
    dev_bytes_ += alloc_d(exp_w_, nu * sizeof(float));
    dev_bytes_ += alloc_d(nan_dev_, sizeof(int));
    dev_bytes_ += alloc_d(moe_acc_, C * d * sizeof(int64_t));
    dev_bytes_ += alloc_d(all_idx_, nu * sizeof(int32_t));
    dev_bytes_ += alloc_d(all_w_, nu * sizeof(float));
    dev_bytes_ += alloc_d(sh_d_, C * d * sizeof(float));
    dev_bytes_ += alloc_d(logits_, static_cast<size_t>(kNllSub) * h_.vocab * sizeof(float));

    h_toks_.alloc(C * sizeof(int32_t));
    h_ids_.alloc(nu * sizeof(int));
    h_w_.alloc(nu * sizeof(float));
    h_all_idx_.alloc(nu * sizeof(int32_t));
    h_all_w_.alloc(nu * sizeof(float));
    h_logits_.alloc(static_cast<size_t>(kNllSub) * h_.vocab * sizeof(float));
    h_nan_.alloc(sizeof(int));

    if (!w_.resident()) {
        size_t max_g = 0, max_u = 0, max_dn = 0;
        for (const auto& dl : w_.layers()) {
            if (!dl.is_moe) continue;
            max_g = std::max(max_g, static_cast<size_t>(dl.moe.host_exps.gate_eb));
            max_u = std::max(max_u, static_cast<size_t>(dl.moe.host_exps.up_eb));
            max_dn = std::max(max_dn, static_cast<size_t>(dl.moe.host_exps.down_eb));
        }
        stage_exp_stride_ = align256(std::max(max_g, max_u));
        const size_t down_stride = align256(max_dn);
        stage_up_off_ = static_cast<size_t>(kStageBatch) * stage_exp_stride_;
        stage_down_off_ = 2 * stage_up_off_;
        const size_t buf_bytes = stage_down_off_ + static_cast<size_t>(kStageBatch) * down_stride;
        for (int i = 0; i < 2; ++i) dev_bytes_ += alloc_d(stage_raw_[i], buf_bytes);
    }

    gx_.init(nu, h_.expert_ff, h_.n_expert);
    buckets_.resize(h_.n_expert);
}

void KolibriPrefillEngine::proj(const DevMat& mat, const __half* x16, float* y, int n, cudaStream_t st) {
    dense_gemm({mat.type, mat.ptr(), mat.row_bytes, static_cast<int>(mat.out_rows), static_cast<int>(mat.k)}, x16, y, n,
               st, w_sc_.as<__half>());
}

void KolibriPrefillEngine::run_sliding(KolibriSeqState& st, const KolibriDevLayer& dl, uint32_t l, int n,
                                       cudaStream_t s) {
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    proj(dl.attn.q, x16_.as<__half>(), q_.as<float>(), n, s);
    proj(dl.attn.k, x16_.as<__half>(), k_.as<float>(), n, s);
    proj(dl.attn.v, x16_.as<__half>(), v_.as<float>(), n, s);

    const int prev = static_cast<int>(std::min<int64_t>(st.pos, static_cast<int64_t>(h_.window) - 1));
    if (prev > 0) {
        k_kolibri_ring_to_pf<<<dim3(nkv, prev), 128, 0, s>>>(
            {st.ring[l], pf_k_.as<__half>(), pf_v_.as<__half>(), st.pos, prev, prev + n, nkv, layout_.ring_cap});
    }
    k_kolibri_sliding_prep_pf<<<dim3(nh + nkv, n), 128, 0, s>>>(
        {q_.as<float>(), dl.attn.q_norm.as<float>(), k_.as<float>(), dl.attn.k_norm.as<float>(), v_.as<float>(),
         pf_k_.as<__half>(), pf_v_.as<__half>(), inv_freq_.as<double>(), st.pos, prev, nh, nkv, h_.rms_eps});

    const float scale = 1.0f / std::sqrt(static_cast<float>(h_.head_dim));
    k_kolibri_sliding_attn_pf<<<dim3(nkv, (n + 3) / 4), 384, 0, s>>>({q_.as<float>(), pf_k_.as<__half>(),
                                                                      pf_v_.as<__half>(), x16_.as<__half>(), prev, n,
                                                                      nh, nkv, static_cast<int>(h_.window), scale});

    const int keep = std::min(n, layout_.ring_cap);
    k_kolibri_pf_to_ring<<<dim3(nkv, keep), 128, 0, s>>>(
        {st.ring[l], pf_k_.as<__half>(), pf_v_.as<__half>(), st.pos + n, keep, prev + n, nkv, layout_.ring_cap});
    proj(dl.attn.o, x16_.as<__half>(), y_.as<float>(), n, s);
}

void KolibriPrefillEngine::run_sparse(KolibriSeqState& st, const KolibriDevLayer& dl, uint32_t l, int n,
                                      cudaStream_t s) {
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const bool owns = dl.attn.owns_kv;
    proj(dl.attn.q, x16_.as<__half>(), q_.as<float>(), n, s);
    if (owns) {
        proj(dl.attn.k, x16_.as<__half>(), k_.as<float>(), n, s);
        proj(dl.attn.v, x16_.as<__half>(), v_.as<float>(), n, s);
    }

    k_kolibri_sparse_prep_pf<<<dim3(nh + (owns ? nkv : 0), n), 128, 0, s>>>(
        {q_.as<float>(), dl.attn.q_norm.as<float>(), owns ? k_.as<float>() : nullptr,
         owns ? dl.attn.k_norm.as<float>() : nullptr, owns ? v_.as<float>() : nullptr, st.kv[l],
         owns ? pf_k0_.as<float>() : nullptr, st.pos, nh, nkv, owns ? 1 : 0, h_.rms_eps});

    if (owns) {
        k_kolibri_sparse_flush_pf<<<n, 128, 0, s>>>(st.raw_k0[l], pf_k0_.as<float>(), st.blk_sum[l], st.pos,
                                                    static_cast<int>(h_.pool_block), layout_.raw_cap);
        const int keep = std::min(n, layout_.raw_cap);
        k_kolibri_pf_k0_to_raw<<<keep, 128, 0, s>>>(pf_k0_.as<float>(), st.raw_k0[l], st.pos, n, keep, layout_.raw_cap);
    }

    for (int b0 = 0; b0 < n; b0 += score_batch_) {
        const int sb = std::min(score_batch_, n - b0);
        k_set_step_pos<<<1, 1, 0, s>>>(step_.as<kern::StepParams>(), static_cast<int>(st.pos) + b0, sb);
        const SparseScoreArgs sa{q_.as<float>() + static_cast<int64_t>(b0) * nh * h_.head_dim,
                                 st.kv[l],
                                 st.blk_sum[l],
                                 pool_mask_.as<uint8_t>() + static_cast<int64_t>(b0) * layout_.max_blk,
                                 scores_.as<float>(),
                                 cells_.as<int32_t>() + static_cast<int64_t>(b0) * kKolibriMaxCells,
                                 n_cells_.as<int32_t>() + b0,
                                 q_route_.as<uint8_t>(),
                                 nullptr,
                                 step_.as<kern::StepParams>(),
                                 nh,
                                 nkv,
                                 h_.is_pool_source[l] ? 1 : 0,
                                 owns ? 1 : 0,
                                 static_cast<int>(h_.index_topk),
                                 static_cast<int>(h_.pool_block),
                                 static_cast<int>(h_.pool_blocks),
                                 layout_.max_blk,
                                 static_cast<int>(max_ctx_),
                                 layout_.raw_cap};
        launch_kolibri_sparse_score_pf(sa, sb, s);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(h_.head_dim));
    k_kolibri_sparse_attn_pf<<<dim3(nkv, n), 384, 0, s>>>(
        {q_.as<float>(), st.kv[l], cells_.as<int32_t>(), n_cells_.as<int32_t>(), x16_.as<__half>(), nh, nkv, scale});
    proj(dl.attn.o, x16_.as<__half>(), y_.as<float>(), n, s);
}

void KolibriPrefillEngine::run_dense_ffn(const KolibriDevLayer& dl, int n, cudaStream_t s) {
    const int d = static_cast<int>(h_.d);
    const int ff = static_cast<int>(h_.dense_ff);
    for (int b0 = 0; b0 < n; b0 += dense_sub_) {
        const int cnt = std::min(dense_sub_, n - b0);
        const __half* xb = x16_.as<__half>() + static_cast<int64_t>(b0) * d;
        proj(dl.dense_gate, xb, dg_.as<float>(), cnt, s);
        proj(dl.dense_up, xb, du_.as<float>(), cnt, s);
        const int total = cnt * ff;
        kern::k_silu_mul_to_f16<<<(total + 255) / 256, 256, 0, s>>>(dg_.as<float>(), du_.as<float>(), q_.as<__half>(),
                                                                    total);
        proj(dl.dense_down, q_.as<__half>(), y_.as<float>() + static_cast<int64_t>(b0) * d, cnt, s);
    }
}

void KolibriPrefillEngine::enqueue_host_batch(const KolibriHostMoeExps& he, const std::vector<int>& host_exps,
                                              size_t start, size_t cnt, int buf_idx) {
    const cudaStream_t cs = copy_stream_.get();
    cuda_check(cudaStreamWaitEvent(cs, ev_free_[buf_idx], 0), "kolibri pf wait free");
    uint8_t* base = stage_raw_[buf_idx].as<uint8_t>();
    const size_t down_stride = align256(static_cast<size_t>(he.down_eb));
    for (size_t i = 0; i < cnt; ++i) {
        const int e = host_exps[start + i];
        cuda_check(cudaMemcpyAsync(base + i * stage_exp_stride_, he.gate + static_cast<int64_t>(e) * he.gate_eb,
                                   he.gate_eb, cudaMemcpyHostToDevice, cs),
                   "kolibri pf stage gate");
        cuda_check(cudaMemcpyAsync(base + stage_up_off_ + i * stage_exp_stride_,
                                   he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb, cudaMemcpyHostToDevice, cs),
                   "kolibri pf stage up");
        cuda_check(
            cudaMemcpyAsync(base + stage_down_off_ + i * down_stride, he.down + static_cast<int64_t>(e) * he.down_eb,
                            he.down_eb, cudaMemcpyHostToDevice, cs),
            "kolibri pf stage down");
    }
    cuda_check(cudaEventRecord(ev_stage_[buf_idx], cs), "kolibri pf rec stage");
}

void KolibriPrefillEngine::run_shared_expert(const KolibriDevMoe& dm, int n, cudaStream_t s) {
    const int sh_ff = static_cast<int>(h_.shexp_ff);
    proj(dm.shexp_gate, x16_.as<__half>(), dg_.as<float>(), n, s);
    proj(dm.shexp_up, x16_.as<__half>(), du_.as<float>(), n, s);
    kern::k_silu_mul_to_f16<<<(n * sh_ff + 255) / 256, 256, 0, s>>>(dg_.as<float>(), du_.as<float>(), q_.as<__half>(),
                                                                    n * sh_ff);
    proj(dm.shexp_down, q_.as<__half>(), sh_d_.as<float>(), n, s);
}

void KolibriPrefillEngine::build_moe_buckets(const KolibriDevLayer& dl, KolibriOffload* offload, int n,
                                             std::vector<std::pair<int, int>>& vram_exps, std::vector<int>& host_exps) {
    const int nu = static_cast<int>(h_.n_expert_used);
    for (auto& b : buckets_) {
        b.toks.clear();
        b.ws.clear();
    }
    const int* ids = h_ids_.as<int>();
    const float* ws = h_w_.as<float>();
    for (int t = 0; t < n; ++t) {
        for (int k = 0; k < nu; ++k) {
            const int e = ids[t * nu + k];
            buckets_[e].toks.push_back(t);
            buckets_[e].ws.push_back(ws[t * nu + k]);
        }
    }
    int32_t* flat_i = h_all_idx_.as<int32_t>();
    float* flat_w = h_all_w_.as<float>();
    int cur_off = 0;
    vram_exps.reserve(h_.n_expert);
    for (int e = 0; e < static_cast<int>(h_.n_expert); ++e) {
        auto& b = buckets_[e];
        b.offset = cur_off;
        if (b.toks.empty()) continue;
        std::memcpy(flat_i + cur_off, b.toks.data(), b.toks.size() * sizeof(int32_t));
        std::memcpy(flat_w + cur_off, b.ws.data(), b.ws.size() * sizeof(float));
        cur_off += static_cast<int>(b.toks.size());
        const int slot = w_.resident() ? e : (offload ? offload->lookup_slot(dl.moe_ord, e) : -1);
        if (slot >= 0) {
            vram_exps.emplace_back(e, slot);
        } else {
            host_exps.push_back(e);
        }
    }
}

void KolibriPrefillEngine::run_host_experts(const KolibriDevMoe& dm, const std::vector<int>& host_exps,
                                            const std::vector<int>& counts, const std::vector<int>& offsets,
                                            cudaStream_t s) {
    const KolibriHostMoeExps& he = dm.host_exps;
    const size_t down_stride = align256(static_cast<size_t>(he.down_eb));
    const GxShape shape{static_cast<int>(h_.d), static_cast<int>(h_.expert_ff), static_cast<int>(h_.d)};
    enqueue_host_batch(he, host_exps, 0, std::min<size_t>(kStageBatch, host_exps.size()), 0);
    for (size_t pos = 0, step = 0; pos < host_exps.size(); pos += kStageBatch, ++step) {
        const int cur = static_cast<int>(step & 1);
        const size_t cnt = std::min<size_t>(kStageBatch, host_exps.size() - pos);
        if (pos + kStageBatch < host_exps.size()) {
            enqueue_host_batch(he, host_exps, pos + kStageBatch,
                               std::min<size_t>(kStageBatch, host_exps.size() - pos - kStageBatch), cur ^ 1);
        }
        cuda_check(cudaStreamWaitEvent(s, ev_stage_[cur], 0), "kolibri pf wait stage");
        std::vector<std::pair<int, int>> batch_exps;
        batch_exps.reserve(cnt);
        for (size_t i = 0; i < cnt; ++i) batch_exps.emplace_back(host_exps[pos + i], static_cast<int>(i));
        const uint8_t* base = stage_raw_[cur].as<uint8_t>();
        const GxWeights gw{base,
                           base + stage_up_off_,
                           base + stage_down_off_,
                           dm.gate_exps.row_bytes,
                           static_cast<int64_t>(stage_exp_stride_),
                           dm.down_exps.row_bytes,
                           static_cast<int64_t>(down_stride),
                           he.t_gate,
                           he.t_down,
                           dm.up_exps.row_bytes,
                           static_cast<int64_t>(stage_exp_stride_),
                           he.t_up};
        const GxCall call{
            gw,          shape,   x16_.as<__half>(), all_idx_.as<int32_t>(), all_w_.as<float>(), moe_acc_.as<int64_t>(),
            &batch_exps, &counts, &offsets};
        if (!gx_.run(call, s)) throw std::runtime_error("CUDA kolibri1 prefill: unsupported host expert type");
        cuda_check(cudaEventRecord(ev_free_[cur], s), "kolibri pf rec free");
    }
}

void KolibriPrefillEngine::run_moe(const KolibriDevLayer& dl, KolibriOffload* offload, int n, cudaStream_t s) {
    const KolibriDevMoe& dm = dl.moe;
    const int d = static_cast<int>(h_.d);
    const int nu = static_cast<int>(h_.n_expert_used);
    const size_t entries = static_cast<size_t>(n) * nu;

    proj(dm.router, x16_.as<__half>(), router_logits_.as<float>(), n, s);
    k_kolibri_router_sigmoid_raw<<<n, 256, 0, s>>>({router_logits_.as<float>(), dm.router_bias.as<float>(),
                                                    exp_ids_.as<int>(), exp_w_.as<float>(), nan_dev_.as<int>(),
                                                    static_cast<int>(h_.n_expert), nu});
    cuda_check(cudaMemcpyAsync(h_ids_.as<int>(), exp_ids_.as<int>(), entries * sizeof(int), cudaMemcpyDeviceToHost, s),
               "kolibri pf ids d2h");
    cuda_check(
        cudaMemcpyAsync(h_w_.as<float>(), exp_w_.as<float>(), entries * sizeof(float), cudaMemcpyDeviceToHost, s),
        "kolibri pf w d2h");
    cuda_check(cudaEventRecord(ev_route_, s), "kolibri pf rec route");

    run_shared_expert(dm, n, s);
    cuda_check(cudaMemsetAsync(moe_acc_.raw(), 0, static_cast<size_t>(n) * d * sizeof(int64_t), s), "kolibri pf acc");

    cuda_check(cudaEventSynchronize(ev_route_), "kolibri pf sync route");
    std::vector<std::pair<int, int>> vram_exps;
    std::vector<int> host_exps;
    build_moe_buckets(dl, offload, n, vram_exps, host_exps);
    cuda_check(
        cudaMemcpyAsync(all_idx_.raw(), h_all_idx_.as<void>(), entries * sizeof(int32_t), cudaMemcpyHostToDevice, s),
        "kolibri pf idx h2d");
    cuda_check(cudaMemcpyAsync(all_w_.raw(), h_all_w_.as<void>(), entries * sizeof(float), cudaMemcpyHostToDevice, s),
               "kolibri pf w h2d");

    std::vector<int> counts, offsets;
    gx_counts(buckets_, counts, offsets);
    const GxShape shape{d, static_cast<int>(h_.expert_ff), d};

    if (!vram_exps.empty()) {
        const GxWeights gw{dm.gate_exps.ptr(),     dm.up_exps.ptr(),       dm.down_exps.ptr(),
                           dm.gate_exps.row_bytes, dm.gate_exps.exp_bytes, dm.down_exps.row_bytes,
                           dm.down_exps.exp_bytes, dm.gate_exps.type,      dm.down_exps.type,
                           dm.up_exps.row_bytes,   dm.up_exps.exp_bytes,   dm.up_exps.type};
        const GxCall call{
            gw,         shape,   x16_.as<__half>(), all_idx_.as<int32_t>(), all_w_.as<float>(), moe_acc_.as<int64_t>(),
            &vram_exps, &counts, &offsets};
        if (!gx_.run(call, s)) throw std::runtime_error("CUDA kolibri1 prefill: unsupported expert weight type");
    }
    if (!host_exps.empty()) run_host_experts(dm, host_exps, counts, offsets, s);

    const int total = n * d;
    k_kolibri_moe_fix_add<<<(total + 255) / 256, 256, 0, s>>>(moe_acc_.as<int64_t>(), sh_d_.as<float>(), y_.as<float>(),
                                                              total);
}

void KolibriPrefillEngine::compute_nll(const int32_t* tokens, int n, int off, int m, std::vector<float>& nll,
                                       cudaStream_t s) {
    const int need = std::min(m, n - 1 - off);
    if (need <= 0) return;
    const DevMat& out = w_.output();
    const int vocab = static_cast<int>(h_.vocab);
    const int d = static_cast<int>(h_.d);
    const size_t w_sc_elems = w_sc_.bytes() / sizeof(__half);
    const size_t tile_floats = q_.bytes() / sizeof(float);
    for (int t0 = 0; t0 < need; t0 += kNllSub) {
        const int cnt = std::min(kNllSub, need - t0);
        const NllStripPlan plan = plan_kolibri_nll_strips({vocab, d, cnt, w_sc_elems, tile_floats});
        if (plan.row_tile <= 0) throw std::logic_error("CUDA kolibri1 prefill: NLL scratch too small");
        const __half* xb = x16_.as<__half>() + static_cast<int64_t>(t0) * d;
        // Tile w_.output() in row strips backed by w_sc_ so every quant type and shape uses dequant scratch.
        for (int si = 0; si < plan.n_strips; ++si) {
            const NllStripSlice sl = kolibri_nll_strip(vocab, plan.row_tile, out.row_bytes, si);
            dense_gemm({out.type, out.ptr() + sl.byte_off, out.row_bytes, sl.rows, d}, xb, q_.as<float>(), cnt, s,
                       w_sc_.as<__half>());
            for (int b = 0; b < cnt; ++b) {
                cuda_check(cudaMemcpyAsync(logits_.as<float>() + static_cast<int64_t>(b) * vocab + sl.row_off,
                                           q_.as<float>() + static_cast<int64_t>(b) * sl.rows,
                                           static_cast<size_t>(sl.rows) * sizeof(float), cudaMemcpyDeviceToDevice, s),
                           "kolibri pf nll tile");
            }
        }
        const size_t bytes = static_cast<size_t>(cnt) * static_cast<size_t>(vocab) * sizeof(float);
        cuda_check(cudaMemcpyAsync(h_logits_.as<float>(), logits_.raw(), bytes, cudaMemcpyDeviceToHost, s),
                   "kolibri pf nll d2h");
        cuda_check(cudaStreamSynchronize(s), "kolibri pf nll sync");
        for (int i = 0; i < cnt; ++i) {
            nll[off + t0 + i] = static_cast<float>(backend::neg_log_p(
                h_logits_.as<float>() + static_cast<size_t>(i) * vocab, vocab, tokens[off + t0 + i + 1]));
        }
    }
}

void KolibriPrefillEngine::prefill(KolibriSeqState& st, KolibriOffload* offload, const int32_t* tokens, int n,
                                   std::vector<float>* nll, cudaStream_t s) {
    if (n <= 0) return;
    if (st.pos + n > max_ctx_) throw std::runtime_error("CUDA kolibri1: context length exceeded");
    check_token_ids(tokens, n, h_.vocab, "CUDA kolibri1 prefill");
    if (nll) nll->assign(n > 1 ? n - 1 : 0, 0.0f);
    const int d = static_cast<int>(h_.d);
    const DevMat& emb = w_.tok_embd();

    for (int off = 0; off < n; off += chunk_) {
        if (backend::prefill_stop_requested(stop_)) throw backend::PrefillAborted();
        const int m = std::min(chunk_, n - off);
        std::memcpy(h_toks_.as<int32_t>(), tokens + off, static_cast<size_t>(m) * sizeof(int32_t));
        cuda_check(cudaMemcpyAsync(toks_.raw(), h_toks_.as<void>(), static_cast<size_t>(m) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s),
                   "kolibri pf toks h2d");
        cuda_check(cudaMemsetAsync(nan_dev_.raw(), 0, sizeof(int), s), "kolibri pf nan zero");

        kern::k_embed_batch<<<dim3((d + 255) / 256, m), 256, 0, s>>>(
            {emb.ptr(), emb.type, emb.row_bytes, d, toks_.as<int32_t>(), m, r_.as<float>()});
        k_kolibri_sandwich_f16<<<m, 256, 0, s>>>(
            {r_.as<float>(), nullptr, nullptr, w_.layers()[0].attn_norm.as<float>(), x16_.as<__half>(), d, h_.rms_eps});

        for (uint32_t l = 0; l < h_.n_layer; ++l) {
            const KolibriDevLayer& dl = w_.layers()[l];
            if (dl.is_window) {
                run_sliding(st, dl, l, m, s);
            } else {
                run_sparse(st, dl, l, m, s);
            }
            k_kolibri_sandwich_f16<<<m, 256, 0, s>>>({r_.as<float>(), y_.as<float>(), dl.post_attn_norm.as<float>(),
                                                      dl.ffn_norm.as<float>(), x16_.as<__half>(), d, h_.rms_eps});
            if (dl.is_moe) {
                run_moe(dl, offload, m, s);
            } else {
                run_dense_ffn(dl, m, s);
            }
            const bool last = (l + 1 == h_.n_layer);
            const float* next_w = last ? w_.output_norm().as<float>() : w_.layers()[l + 1].attn_norm.as<float>();
            __half* out16 = (last && !nll) ? nullptr : x16_.as<__half>();
            k_kolibri_sandwich_f16<<<m, 256, 0, s>>>(
                {r_.as<float>(), y_.as<float>(), dl.post_ffn_norm.as<float>(), next_w, out16, d, h_.rms_eps});
        }

        if (nll) compute_nll(tokens, n, off, m, *nll, s);
        cuda_check(cudaMemcpyAsync(h_nan_.as<void>(), nan_dev_.raw(), sizeof(int), cudaMemcpyDeviceToHost, s),
                   "kolibri pf nan d2h");
        cuda_check(cudaStreamSynchronize(s), "kolibri pf chunk sync");
        nan_rows_ += *h_nan_.as<int>();
        st.tokens.insert(st.tokens.end(), tokens + off, tokens + off + m);
        st.pos += m;
    }
}

}  // namespace tona::cuda::kolibri
