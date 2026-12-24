// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// MoE prefill bucketing, VRAM expert Tensor-Core GEMMs, and double-buffered async PCIe expert streaming.
#include <algorithm>
#include <chrono>
#include <cstring>

#include "backends/cuda/kernels/dequant_elem.h"
#include "backends/cuda/kernels/moe_tc_gemm.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/prefill_ops.h"
#include "backends/cuda/prefill.h"

namespace tona::cuda {

namespace {

constexpr int kStageBatch = 8;

}  // namespace

void PrefillEngine::run_one_expert(const DevMoe& moe, const ExpPtrs& ep, const ExpBucket& bk, cudaStream_t st) {
    const int nt = static_cast<int>(bk.toks.size());
    if (nt <= 0) return;
    const int d = static_cast<int>(h_.d);
    const int eff = static_cast<int>(h_.expert_ff);
    const int32_t* tidx = m_.all_idx + bk.offset;
    const float* tw = m_.all_w + bk.offset;
    kern::k_moe_gather_f16<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(m_.xn_f16, tidx, m_.a_f16, d, nt);
    gemm_raw({moe.gate_exps.type, ep.g, moe.gate_exps.row_bytes, eff, d}, m_.a_f16, m_.y0, nt, st);
    gemm_raw({moe.up_exps.type, ep.u, moe.up_exps.row_bytes, eff, d}, m_.a_f16, m_.y1, nt, st);
    kern::k_silu_mul_to_f16<<<(nt * eff + 255) / 256, 256, 0, st>>>(m_.y0, m_.y1, m_.a_f16, nt * eff);
    gemm_raw({moe.down_exps.type, ep.d, moe.down_exps.row_bytes, d, eff}, m_.a_f16, m_.y0, nt, st);
    kern::k_moe_scatter_add<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(m_.y0, tidx, tw, m_.moe_acc, d, nt);
}

void PrefillEngine::run_one_expert_slice(const DevMoe& moe, const ExpPtrs& ep, const ExpBucket& bk, int sidx) {
    const int nt = static_cast<int>(bk.toks.size());
    if (nt <= 0) return;
    cudaStream_t st = moe_streams_[sidx].get();
    const int d = static_cast<int>(h_.d);
    const int eff = static_cast<int>(h_.expert_ff);
    const size_t w_stride = w_f16_elems_ / kExpertStreams;
    const size_t a_stride = a_f16_elems_ / kExpertStreams;
    const size_t y_stride = y_elems_ / kExpertStreams;
    __half* wf = m_.w_f16 + static_cast<size_t>(sidx) * w_stride;
    __half* af = m_.a_f16 + static_cast<size_t>(sidx) * a_stride;
    float* y0 = m_.y0 + static_cast<size_t>(sidx) * y_stride;
    float* y1 = m_.y1 + static_cast<size_t>(sidx) * y_stride;
    const int32_t* tidx = m_.all_idx + bk.offset;
    const float* tw = m_.all_w + bk.offset;

    kern::k_moe_gather_f16<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(m_.xn_f16, tidx, af, d, nt);
    kern::launch_dequant_to_f16({moe.gate_exps.type, ep.g, wf, moe.gate_exps.row_bytes, eff, d}, st);
    dense_gemm(f16_mat(wf, eff, d), af, y0, nt, st, nullptr);
    kern::launch_dequant_to_f16({moe.up_exps.type, ep.u, wf, moe.up_exps.row_bytes, eff, d}, st);
    dense_gemm(f16_mat(wf, eff, d), af, y1, nt, st, nullptr);
    kern::k_silu_mul_to_f16<<<(nt * eff + 255) / 256, 256, 0, st>>>(y0, y1, af, nt * eff);
    kern::launch_dequant_to_f16({moe.down_exps.type, ep.d, wf, moe.down_exps.row_bytes, d, eff}, st);
    dense_gemm(f16_mat(wf, d, eff), af, y0, nt, st, nullptr);
    kern::k_moe_scatter_add_atomic<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(y0, tidx, tw, m_.moe_acc, d, nt);
}

bool PrefillEngine::moe_tc_eligible(const DevMoe& moe, size_t n_vram_exps) const {
    const auto supported = [](uint32_t t) { return t == 12 || t == 14 || t == 8; };
    return moe_tc_ && n_vram_exps > 0 && (h_.d % 256) == 0 && (h_.expert_ff % 256) == 0 &&
           moe.gate_exps.type == moe.up_exps.type && supported(moe.gate_exps.type) && supported(moe.down_exps.type);
}

// Fills `tasks` with 32-token tiles per expert (slot = index of its weights); returns the task count and the highest
// token end.
int PrefillEngine::build_moe_tc_tasks(const std::vector<std::pair<int, int>>& experts, int& max_end,
                                      kern::MoeTcTask* tasks) {
    int n_tasks = 0;
    max_end = 0;
    for (const auto& [e, slot] : experts) {
        const ExpBucket& bk = buckets_[e];
        const int nt = static_cast<int>(bk.toks.size());
        if (nt <= 0) continue;
        max_end = std::max(max_end, bk.offset + nt);
        for (int m0 = 0; m0 < nt; m0 += 32) {
            tasks[n_tasks++] = {slot, bk.offset, m0, std::min(32, nt - m0)};
        }
    }
    return n_tasks;
}

// Grouped tensor-core path over the given experts; false means "not taken" and the caller uses cuBLASLt. The same
// kernels run for the experts in VRAM slots and for streamed ones, so a token's result does not depend on which experts
// the cache holds (tokens under TONA_DETERMINISTIC=1 must not depend on residency).
bool PrefillEngine::run_experts_tc(const TcWeights& w, const std::vector<std::pair<int, int>>& experts,
                                   cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int eff = static_cast<int>(h_.expert_ff);
    // Two regions of the host task list: the copy of the last call may still be queued behind its kernels
    const int region = tasks_region_++ & 1;
    cuda_check(cudaEventSynchronize(ev_tasks_[region]), "pf tasks region free");
    auto* tasks = h_moe_tasks_.as<kern::MoeTcTask>() + static_cast<size_t>(region) * tasks_cap_;
    int max_end = 0;
    const int n_tasks = build_moe_tc_tasks(experts, max_end, tasks);
    if (n_tasks <= 0) return true;
    const size_t task_bytes = static_cast<size_t>(n_tasks) * sizeof(kern::MoeTcTask);
    if (static_cast<size_t>(max_end) * eff > w_f16_elems_ || task_bytes > y_elems_ * sizeof(float)) return false;
    auto* d_tasks = reinterpret_cast<kern::MoeTcTask*>(m_.y0);
    cuda_check(cudaMemcpyAsync(d_tasks, tasks, task_bytes, cudaMemcpyHostToDevice, st), "pf moe_tc tasks");
    cuda_check(cudaEventRecord(ev_tasks_[region], st), "pf ev_tasks");
    prof_.mark(st, stage_host_ ? "host_tasks" : "vram_tasks");
    kern::MoeTcGateUpArgs ga{m_.xn_f16, w.gate, w.up,    m_.all_idx, d_tasks, m_.w_f16,
                             w.row_g,   w.eb_g, w.row_u, w.eb_u,     d,       eff};
    kern::MoeTcDownArgs da{m_.w_f16, w.down, m_.all_idx, m_.all_w, d_tasks, m_.moe_acc, w.row_d, w.eb_d, d, eff};
    const bool gu = kern::launch_moe_tc_gate_up(w.type_g, w.type_u, n_tasks, ga, st);
    prof_.mark(st, stage_host_ ? "host_gate_up" : "vram_gate_up");
    const bool dn = gu && kern::launch_moe_tc_down(w.type_d, n_tasks, da, st);
    prof_.mark(st, stage_host_ ? "host_down" : "vram_down");
    return dn;
}

bool PrefillEngine::run_vram_experts_tc(const DevMoe& moe, const std::vector<std::pair<int, int>>& vram_exps,
                                        cudaStream_t st) {
    const TcWeights w = tc_weights_resident(moe);
    return run_experts_tc(w, vram_exps, st);
}

// A staged batch of streamed experts (host_exps[base .. base + cnt), weights at `raw`, one expert per stage stride)
bool PrefillEngine::run_staged_experts_tc(const DevMoe& moe, const std::vector<int>& host_exps, size_t base, size_t cnt,
                                          const uint8_t* raw, cudaStream_t st) {
    std::vector<std::pair<int, int>> batch;
    for (size_t i = 0; i < cnt; ++i) batch.emplace_back(host_exps[base + i], static_cast<int>(i));
    const TcWeights w = tc_weights_staged(moe, raw, stage_exp_stride_, stage_up_off_, stage_down_off_);
    return run_experts_tc(w, batch, st);
}

// Experts of the types the grouped kernels of kernels/ik_expert_gemm.h decode (the ones moe_tc does not take); false:
// not taken
bool PrefillEngine::run_grouped(const TcWeights& tw, const std::vector<std::pair<int, int>>& experts, cudaStream_t st) {
    GxWeights gw{};
    if (!own_moe_ || experts.empty() || !gx_from_tc(tw, gw)) return false;
    std::vector<int> counts, offsets;
    gx_counts(buckets_, counts, offsets);
    const GxShape shape{static_cast<int>(h_.d), static_cast<int>(h_.expert_ff), static_cast<int>(h_.d)};
    return gx_.run({gw, shape, m_.xn_f16, m_.all_idx, m_.all_w, m_.moe_acc, &experts, &counts, &offsets}, st);
}

void PrefillEngine::run_vram_experts(const DevMoe& moe, const std::vector<std::pair<int, int>>& vram_exps,
                                     cudaStream_t st) {
    if (moe_tc_eligible(moe, vram_exps.size()) && run_vram_experts_tc(moe, vram_exps, st)) return;
    if (run_grouped(tc_weights_resident(moe), vram_exps, st)) return;
    const int max_slice_nt = chunk_size_ / kExpertStreams;
    const size_t exp_w_elems = static_cast<size_t>(h_.d) * h_.expert_ff;
    const bool use_par =
        vram_exps.size() >= 4 && (exp_w_elems * kExpertStreams <= w_f16_elems_) &&
        (static_cast<size_t>(max_slice_nt) * std::max<size_t>(h_.d, h_.expert_ff) * kExpertStreams <= a_f16_elems_);
    auto mk_ep = [&](int slot) -> ExpPtrs {
        return {moe.gate_exps.ptr() + static_cast<int64_t>(slot) * moe.gate_exps.exp_bytes,
                moe.up_exps.ptr() + static_cast<int64_t>(slot) * moe.up_exps.exp_bytes,
                moe.down_exps.ptr() + static_cast<int64_t>(slot) * moe.down_exps.exp_bytes};
    };
    if (!use_par) {
        for (const auto& [e, slot] : vram_exps) run_one_expert(moe, mk_ep(slot), buckets_[e], st);
        return;
    }
    cuda_check(cudaEventRecord(ev_moe_go_, st), "pf ev_moe_go");
    for (int s = 0; s < kExpertStreams; ++s) {
        cuda_check(cudaStreamWaitEvent(moe_streams_[s].get(), ev_moe_go_, 0), "pf moe wait go");
    }
    std::vector<std::pair<int, int>> big_exps;
    int rr = 0;
    for (const auto& [e, slot] : vram_exps) {
        if (static_cast<int>(buckets_[e].toks.size()) > max_slice_nt) {
            big_exps.emplace_back(e, slot);
            continue;
        }
        run_one_expert_slice(moe, mk_ep(slot), buckets_[e], rr % kExpertStreams);
        ++rr;
    }
    for (int s = 0; s < kExpertStreams; ++s) {
        cuda_check(cudaEventRecord(ev_moe_done_[s], moe_streams_[s].get()), "pf ev_moe_done");
        cuda_check(cudaStreamWaitEvent(st, ev_moe_done_[s], 0), "pf moe join");
    }
    for (const auto& [e, slot] : big_exps) run_one_expert(moe, mk_ep(slot), buckets_[e], st);
}

void PrefillEngine::enqueue_host_batch(const HostLayerExps& he, const std::vector<int>& host_exps, size_t start,
                                       size_t cnt, int buf_idx) {
    cudaStream_t cst = copy_stream_.get();
    uint8_t* base = m_.stage_raw[buf_idx];
    prof_.copy_begin(cst);
    for (size_t i = 0; i < cnt; ++i) {
        const int e = host_exps[start + i];
        uint8_t* dst = base + i * stage_exp_stride_;
        cuda_check(cudaMemcpyAsync(dst, he.gate + static_cast<int64_t>(e) * he.gate_eb, he.gate_eb,
                                   cudaMemcpyHostToDevice, cst),
                   "pf h2d gate");
        cuda_check(cudaMemcpyAsync(dst + stage_up_off_, he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb,
                                   cudaMemcpyHostToDevice, cst),
                   "pf h2d up");
        cuda_check(cudaMemcpyAsync(dst + stage_down_off_, he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb,
                                   cudaMemcpyHostToDevice, cst),
                   "pf h2d down");
    }
    cuda_check(cudaEventRecord(ev_stage_[buf_idx], cst), "pf ev_stage");
    prof_.copy_end(cst);
}

void PrefillEngine::build_buckets(uint32_t l, int n_tok, OffloadEngine* offload,
                                  std::vector<std::pair<int, int>>& vram_exps, std::vector<int>& host_exps,
                                  cudaStream_t st) {
    for (auto& b : buckets_) {
        b.toks.clear();
        b.ws.clear();
        b.offset = 0;
    }
    const int n_used = static_cast<int>(h_.n_expert_used);
    const int* ids = h_exp_ids_.as<int>();
    const float* ew = h_exp_w_.as<float>();
    for (int t = 0; t < n_tok; ++t) {
        for (int k = 0; k < n_used; ++k) {
            const int e = ids[t * n_used + k];
            buckets_[e].toks.push_back(t);
            buckets_[e].ws.push_back(ew[t * n_used + k]);
        }
    }
    int32_t* flat_i = h_all_idx_.as<int32_t>();
    float* flat_w = h_all_w_.as<float>();
    int off = 0;
    for (int e = 0; e < static_cast<int>(h_.n_expert); ++e) {
        auto& bk = buckets_[e];
        if (bk.toks.empty()) continue;
        bk.offset = off;
        std::memcpy(flat_i + off, bk.toks.data(), bk.toks.size() * sizeof(int32_t));
        std::memcpy(flat_w + off, bk.ws.data(), bk.ws.size() * sizeof(float));
        off += static_cast<int>(bk.toks.size());
        const int slot = w_.resident() ? e : offload->lookup_slot(l, e);
        if (slot >= 0) {
            vram_exps.emplace_back(e, slot);
        } else {
            host_exps.push_back(e);
        }
    }
    if (off > 0) {
        cuda_check(
            cudaMemcpyAsync(m_.all_idx, flat_i, static_cast<size_t>(off) * sizeof(int32_t), cudaMemcpyHostToDevice, st),
            "pf flat idx");
        cuda_check(
            cudaMemcpyAsync(m_.all_w, flat_w, static_cast<size_t>(off) * sizeof(float), cudaMemcpyHostToDevice, st),
            "pf flat w");
    }
}

void PrefillEngine::run_moe_layer(uint32_t l, int n_tok, OffloadEngine* offload, cudaStream_t st) {
    kern::upload_quant_tables();
    const DevMoe& moe = w_.layers()[l].moe;
    const int d = static_cast<int>(h_.d);
    const int n_used = static_cast<int>(h_.n_expert_used);
    const int sff = static_cast<int>(h_.shexp_ff);

    gemm_mat(moe.router, m_.xn_f16, m_.router, n_tok, st);
    kern::RouterArgs ra{m_.router, m_.exp_ids, m_.exp_w, m_.nan, static_cast<int>(h_.n_expert), n_used};
    kern::k_router_topk<<<n_tok, 32, 0, st>>>(ra);
    const size_t total_nu = static_cast<size_t>(n_tok) * n_used;
    cuda_check(cudaMemcpyAsync(h_exp_ids_.as<int>(), m_.exp_ids, total_nu * sizeof(int), cudaMemcpyDeviceToHost, st),
               "pf d2h ids");
    cuda_check(cudaMemcpyAsync(h_exp_w_.as<float>(), m_.exp_w, total_nu * sizeof(float), cudaMemcpyDeviceToHost, st),
               "pf d2h w");
    gemm_mat(moe.shexp_gate, m_.xn_f16, m_.y0, n_tok, st);
    gemm_mat(moe.shexp_up, m_.xn_f16, m_.y1, n_tok, st);
    kern::k_silu_mul_to_f16<<<(n_tok * sff + 255) / 256, 256, 0, st>>>(m_.y0, m_.y1, m_.a_f16, n_tok * sff);
    gemm_mat(moe.shexp_down, m_.a_f16, m_.sh_down, n_tok, st);
    cuda_check(cudaMemsetAsync(m_.moe_acc, 0, static_cast<size_t>(n_tok) * d * sizeof(int64_t), st), "pf zero acc");
    prof_.mark(st, "moe_route_shexp");
    cuda_check(cudaStreamSynchronize(st), "pf sync route");

    std::vector<std::pair<int, int>> vram_exps;
    std::vector<int> host_exps;
    const auto t_build = std::chrono::steady_clock::now();
    build_buckets(l, n_tok, offload, vram_exps, host_exps, st);
    prof_.host_span_ms("host_buckets",
                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_build).count());

    // Overlap first host expert batch PCIe transfer with all VRAM-resident expert GEMMs.
    const HostLayerExps& he = w_.layers()[l].host_exps;
    if (!host_exps.empty()) {
        enqueue_host_batch(he, host_exps, 0, std::min<size_t>(kStageBatch, host_exps.size()), 0);
    }
    stage_host_ = false;
    run_vram_experts(moe, vram_exps, st);
    prof_.mark(st, "vram_rest");
    stage_host_ = true;
    for (size_t base = 0; base < host_exps.size(); base += kStageBatch) {
        const int cur = static_cast<int>((base / kStageBatch) & 1);
        const int nxt = cur ^ 1;
        const size_t cnt = std::min<size_t>(kStageBatch, host_exps.size() - base);
        const size_t next_base = base + kStageBatch;
        if (next_base < host_exps.size()) {
            if (base >= kStageBatch) {
                cuda_check(cudaStreamWaitEvent(copy_stream_.get(), ev_free_[nxt], 0), "pf wait free");
            }
            enqueue_host_batch(he, host_exps, next_base, std::min<size_t>(kStageBatch, host_exps.size() - next_base),
                               nxt);
        }
        prof_.mark(st, "host_prev");
        cuda_check(cudaStreamWaitEvent(st, ev_stage_[cur], 0), "pf wait stage");
        prof_.mark(st, "host_wait_h2d");
        const uint8_t* raw = m_.stage_raw[cur];
        // The same kernel as for resident experts: a token's result does not depend on which experts the cache holds
        if (moe_tc_eligible(moe, cnt) && run_staged_experts_tc(moe, host_exps, base, cnt, raw, st)) {
            cuda_check(cudaEventRecord(ev_free_[cur], st), "pf ev_free");
            continue;
        }
        std::vector<std::pair<int, int>> batch;
        for (size_t i = 0; i < cnt; ++i) batch.emplace_back(host_exps[base + i], static_cast<int>(i));
        if (run_grouped(tc_weights_staged(moe, raw, stage_exp_stride_, stage_up_off_, stage_down_off_), batch, st)) {
            cuda_check(cudaEventRecord(ev_free_[cur], st), "pf ev_free");
            continue;
        }
        for (size_t i = 0; i < cnt; ++i) {
            const uint8_t* ep_base = raw + i * stage_exp_stride_;
            run_one_expert(moe, {ep_base, ep_base + stage_up_off_, ep_base + stage_down_off_},
                           buckets_[host_exps[base + i]], st);
        }
        cuda_check(cudaEventRecord(ev_free_[cur], st), "pf ev_free");
    }
    prof_.mark(st, "host_rest");
    stage_host_ = false;
    kern::k_moe_prefill_finish<<<n_tok, 256, 0, st>>>(m_.H, m_.moe_acc, m_.sh_down, moe.shexp_gate_inp.as<float>(),
                                                      m_.xn_f32, d);
    prof_.mark(st, "moe_finish");
}

}  // namespace tona::cuda
