// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prefetch ring and diagnostics of the batched Coder prefill (the schedule of the host-to-device expert copies,
// research/measurements/2026-12-01-cuda-prefill-copies.md)
#include <chrono>
#include <cstdio>

#include "backends/cuda/gemm/moe_tc_weights.h"
#include "backends/cuda/models/qwen4exp/q4_prefill.h"
#include "base/env.h"

namespace tona::cuda {

// The expert/token lists of a layer are small (about 40 KB) but a DMA copy of them queues behind the ring's large
// copies in the one host-to-device engine, so with the ring they are read by the kernels from mapped pinned memory. Two
// lanes when the sweep pipelines the attention half of a chunk with the expert half of the one before.
void Q4PrefillEngine::alloc_lanes(size_t max_assign) {
    pf_mapped_ = (ring_plan_.depth > 0 || sweep_chunks() > 1) && stage_exp_stride_ > 0;
    pipelined_ = pf_mapped_ && sweep_chunks() > 1 && !env::integer("TONA_CUDA_PF_NOPIPE", 0);
    h_toks_.alloc_mapped(sweep_chunks() * static_cast<size_t>(chunk_size_) * sizeof(int32_t));
    m_.toks = h_toks_.dev_as<int32_t>();
    for (PfLane& ln : lane_) {
        ln.h_ids.alloc(max_assign * sizeof(int));
        ln.h_w.alloc(max_assign * sizeof(float));
        if (pf_mapped_) {
            ln.h_all_idx.alloc_mapped(max_assign * sizeof(int32_t));
            ln.h_all_w.alloc_mapped(max_assign * sizeof(float));
        } else {
            ln.h_all_idx.alloc(max_assign * sizeof(int32_t));
            ln.h_all_w.alloc(max_assign * sizeof(float));
        }
    }
    if (pf_mapped_) {
        m_.all_idx = lane_[0].h_all_idx.dev_as<int32_t>();
        m_.all_w = lane_[0].h_all_w.dev_as<float>();
    }
}

// Lane c of a sweep: its buffers replace the pool's for the layer; -1 restores the pool's
void Q4PrefillEngine::bind_lane(int c) {
    if (!pipelined_) return;
    if (c < 0) {
        m_.mixed = m_def_.mixed, m_.mixed16 = m_def_.mixed16, m_.inject = m_def_.inject, m_.sh_down = m_def_.sh_down;
        m_.moe_acc = m_def_.moe_acc;
        m_.all_idx = m_def_.all_idx, m_.all_w = m_def_.all_w;
        cur_ = 0;
        return;
    }
    cur_ = c % static_cast<int>(lane_.size());
    const PfLane& ln = lane_[cur_];
    m_.mixed = ln.mixed, m_.mixed16 = ln.mixed16, m_.inject = ln.inject, m_.sh_down = ln.sh_down;
    m_.moe_acc = ln.moe_acc;
    m_.all_idx = ln.h_all_idx.dev_as<int32_t>(), m_.all_w = ln.h_all_w.dev_as<float>();
}

size_t Q4PrefillEngine::ring_bytes() const {
    return static_cast<size_t>(ring_plan_.depth) * ring_plan_.experts * stage_exp_stride_;
}

// The ring follows the phases in the pool; returns the size of the whole pool
size_t Q4PrefillEngine::bind_ring(uint8_t* base, size_t end) {
    const size_t bytes = ring_plan_.depth > 0 ? ring_bytes() : 0;
    ring_mem_ = base && bytes ? base + end : nullptr;
    return end + ((bytes + 255) & ~size_t{255});
}

void Q4PrefillEngine::ring_configure() {
    if (stage_exp_stride_ == 0) return;
    ring_.configure(ring_plan_.depth, static_cast<int>(h_.n_expert),
                    {stage_exp_stride_, stage_up_off_, stage_down_off_}, ring_mem_, ring_bytes());
}

void Q4PrefillEngine::ring_end(cudaStream_t st, bool check_error) {
    const cudaError_t err = cudaStreamSynchronize(st);
    bind_lane(-1);
    ring_.end();
    ring_on_ = false;
    std::unique_ptr<PfDiag> diag = std::move(pf_diag_);
    if (diag && err == cudaSuccess && check_error) {
        diag_report(*diag,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_run0_).count());
    }
    if (check_error) cuda_check(err, "q4 pf finish");
}

void Q4PrefillEngine::ring_begin(const Q4PrefillReq& req) {
    step_ = 0;
    ring_on_ = false;
    t_run0_ = std::chrono::steady_clock::now();
    pf_diag_ = env::integer("TONA_PF_DIAG", 0) ? std::make_unique<PfDiag>() : nullptr;
    if (!ring_.enabled() || !req.offload || w_.resident() || req.n <= chunk_size_) return;
    ring_on_ = ring_.begin(ring_lists(req.offload), ring_steps(req));
}

// The experts of every layer that are outside VRAM now
std::vector<std::vector<int>> Q4PrefillEngine::ring_lists(const Q4OffloadEngine* offload) const {
    std::vector<std::vector<int>> lists(h_.n_layer);
    for (uint32_t l = 0; l < h_.n_layer; ++l)
        for (int e = 0; e < static_cast<int>(h_.n_expert); ++e)
            if (offload->lookup_slot(l, e) < 0) lists[l].push_back(e);
    return lists;
}

// Layer steps of a prefill: sweeps times layers, the key of the ring
size_t Q4PrefillEngine::ring_steps(const Q4PrefillReq& req) const {
    const size_t per = sweep_chunks() * static_cast<size_t>(chunk_size_);
    return ((static_cast<size_t>(req.n) + per - 1) / per) * h_.n_layer;
}

// At the start of a layer: the copies of the layers ahead (the ring holds them)
void Q4PrefillEngine::ring_step(cudaStream_t st) {
    (void)st;
    if (!ring_on_) return;
    const auto t0 = std::chrono::steady_clock::now();
    ring_.issue(
        std::min(step_ + static_cast<size_t>(ring_.depth()) - 1, sweep_end_step_),
        [this](size_t l) -> const HostLayerExps& { return w_.layers()[l].host_exps; }, h_.n_layer);
    if (pf_diag_)
        pf_diag_->issue_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// The host experts of a layer from the ring buffer: one grouped call, else one expert at a time
void Q4PrefillEngine::run_ring_experts(const DevMoe& moe, const uint8_t* buf,
                                       const std::vector<std::pair<int, int>>& batch, cudaStream_t st) {
    ring_.wait_ready(step_, st);
    const RingLayout& lay = ring_.layout();
    GxWeights gw{};
    if (gx_from_tc(tc_weights_staged(moe, buf, lay.stride, lay.up_off, lay.down_off), gw) &&
        run_grouped(moe, gw, batch, st))
        return;
    for (const auto& [e, i] : batch) {
        const uint8_t* ep = buf + static_cast<size_t>(i) * lay.stride;
        run_one_expert(moe, {ep, ep + lay.up_off, ep + lay.down_off}, buckets_[e], st);
    }
}

void Q4PrefillEngine::diag_report(const PfDiag& diag, double wall_ms) const {
    double moe_phase = 0;
    std::vector<double> per_layer(h_.n_layer, 0.0);
    for (size_t i = 0; i < diag.ev.size(); ++i) {
        const auto& [a, b] = diag.ev[i];
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        moe_phase += ms;
        per_layer[diag.ev_layer[i]] += ms;
    }
    std::fprintf(stderr,
                 "PFDIAG wall %.0f ms | layer-chunks %ld, sync wait %.0f ms, host buckets %.0f ms, ring issue %.0f ms, "
                 "MoE phase on GPU "
                 "%.0f ms | host experts %ld, resident experts %ld, non-resident %ld, ring %d\n",
                 wall_ms, diag.layers, diag.sync_ms, diag.bucket_ms, diag.issue_ms, moe_phase, diag.host_exps,
                 diag.vram_exps, diag.nonres, ring_on_ ? ring_.depth() : 0);
    std::fprintf(stderr, "PFDIAG MoE phase per layer (ms):");
    for (uint32_t l = 0; l < h_.n_layer; ++l) std::fprintf(stderr, " %u:%.0f", l, per_layer[l]);
    std::fprintf(stderr, "\n");
}

void Q4PrefillEngine::diag_layer(uint32_t l, Q4OffloadEngine* offload, const PfLayerTimes& t, cudaStream_t st) {
    pf_diag_->sync_ms += std::chrono::duration<double, std::milli>(t.t1 - t.t0).count();
    pf_diag_->bucket_ms += std::chrono::duration<double, std::milli>(t.t2 - t.t1).count();
    pf_diag_->host_exps += static_cast<long>(t.n_host);
    pf_diag_->vram_exps += static_cast<long>(t.n_vram);
    pf_diag_->layers += 1;
    if (!w_.resident())
        for (int e = 0; e < static_cast<int>(h_.n_expert); ++e)
            if (offload->lookup_slot(l, e) < 0) pf_diag_->nonres += 1;
    CudaEvent ea(0u), eb(0u);
    cuda_check(cudaEventRecord(ea, st), "pf diag event");
    pf_diag_->ev.emplace_back(std::move(ea), std::move(eb));
    pf_diag_->ev_layer.push_back(l);
}

}  // namespace tona::cuda
