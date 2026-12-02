// Prefetch ring and diagnostics of the batched Coder prefill (the schedule of the host-to-device expert copies,
// research/measurements/2026-12-01-cuda-prefill-copies.md)
#include <chrono>
#include <cstdio>

#include "backends/cuda/gemm/gemm_diag.h"
#include "backends/cuda/moe_tc_weights.h"
#include "backends/cuda/q4_prefill.h"
#include "base/env.h"

namespace tona::cuda {

// The expert/token lists of a layer are small (about 40 KB) but a DMA copy of them queues behind the ring's large
// copies in the one host-to-device engine, so with the ring they are read by the kernels from mapped pinned memory
void Q4PrefillEngine::alloc_assign_arrays(size_t max_assign) {
    h_toks_.alloc_mapped(sweep_chunks() * static_cast<size_t>(chunk_size_) * sizeof(int32_t));
    m_.toks = h_toks_.dev_as<int32_t>();
    pf_mapped_ = ring_plan_.depth > 0 && stage_exp_stride_ > 0;
    if (pf_mapped_) {
        h_all_idx_.alloc_mapped(max_assign * sizeof(int32_t));
        h_all_w_.alloc_mapped(max_assign * sizeof(float));
        m_.all_idx = h_all_idx_.dev_as<int32_t>();
        m_.all_w = h_all_w_.dev_as<float>();
    } else {
        h_all_idx_.alloc(max_assign * sizeof(int32_t));
        h_all_w_.alloc(max_assign * sizeof(float));
    }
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

void Q4PrefillEngine::ring_end(cudaStream_t st) {
    cuda_check(cudaStreamSynchronize(st), "q4 pf finish");
    ring_.end();
    ring_on_ = false;
    if (pf_diag_) {
        diag_report(*pf_diag_,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_run0_).count());
        delete pf_diag_;
        pf_diag_ = nullptr;
    }
    GemmDiag::get().report();
}

void Q4PrefillEngine::ring_begin(const Q4PrefillReq& req) {
    step_ = 0;
    ring_on_ = false;
    t_run0_ = std::chrono::steady_clock::now();
    pf_diag_ = env::integer("TONA_PF_DIAG", 0) ? new PfDiag : nullptr;
    if (!ring_.enabled() || !req.offload || w_.resident()) return;
    std::vector<std::vector<int>> lists(h_.n_layer);
    for (uint32_t l = 0; l < h_.n_layer; ++l)
        for (int e = 0; e < static_cast<int>(h_.n_expert); ++e)
            if (req.offload->lookup_slot(l, e) < 0) lists[l].push_back(e);
    const size_t per = sweep_chunks() * static_cast<size_t>(chunk_size_);
    ring_on_ = ring_.begin(lists, ((static_cast<size_t>(req.n) + per - 1) / per) * h_.n_layer);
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
    for (const auto& [a, b] : diag.ev) {
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        moe_phase += ms;
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    std::fprintf(stderr,
                 "PFDIAG wall %.0f ms | layer-chunks %ld, sync wait %.0f ms, host buckets %.0f ms, ring issue %.0f ms, "
                 "MoE phase on GPU "
                 "%.0f ms | host experts %ld, resident experts %ld, non-resident %ld, ring %d\n",
                 wall_ms, diag.layers, diag.sync_ms, diag.bucket_ms, diag.issue_ms, moe_phase, diag.host_exps,
                 diag.vram_exps, diag.nonres, ring_on_ ? ring_.depth() : 0);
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
    cudaEvent_t ea, eb;
    cudaEventCreate(&ea);
    cudaEventCreate(&eb);
    cudaEventRecord(ea, st);
    pf_diag_->ev.emplace_back(ea, eb);
}

}  // namespace tona::cuda
