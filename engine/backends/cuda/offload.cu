// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <chrono>
#include <cstring>

#include "backends/cuda/miss_promote.h"
#include "backends/cuda/offload.h"
#include "backends/cuda/offload_split.h"
#include "backends/cuda/route_trace.h"
#include "base/env.h"

namespace tona::cuda {

namespace {

using Clock = std::chrono::steady_clock;

void choose_lru_fills(LruCache& cache, int fill_k, const std::vector<int>& cpu_exps, std::vector<uint8_t>& pinned_mask,
                      LayerWorkPlan& plan) {
    const int n_fill = std::min(fill_k, static_cast<int>(cpu_exps.size()));
    for (int i = 0; i < n_fill; ++i) {
        const int v = cache.pick_victim(pinned_mask);
        if (v < 0) break;
        const int old_e = cache.slot_expert(v);
        if (old_e >= 0) pinned_mask[old_e] = 1;
        plan.fill_exps.push_back(cpu_exps[i]);
        plan.fill_slots.push_back(v);
    }
}

void fill_cpu_weights(const int* ids, const float* ew, const std::vector<int>& miss_pos, int nb, int nu,
                      LayerWorkPlan& plan) {
    plan.n_cpu_exps = static_cast<int>(plan.cpu_exps.size());
    plan.cpu_w.assign(static_cast<size_t>(nb) * plan.n_cpu_exps, 0.0f);
    for (int b = 0; b < nb; ++b) {
        for (int k = 0; k < nu; ++k) {
            const int e = ids[b * nu + k];
            if (miss_pos[e] >= 0) plan.cpu_w[b * plan.n_cpu_exps + miss_pos[e]] = ew[b * nu + k];
        }
    }
}

}  // namespace

OffloadEngine::OffloadEngine(const Weights& w, const Qwen35Hparams& h) : w_(w), h_(h) {
    fill_k_ = static_cast<int>(std::clamp<int64_t>(env::integer("TONA_CUDA_FILL_K", 2), 0, 8));
    // Pinned experts: every miss crosses PCIe into a slot and the GPU computes it, instead of the CPU (Bolt:
    // research/measurements/2026-11-29-cuda-5060ti-bolt-dflash.md); TONA_CUDA_CPU_KEEP=-1 keeps the CPU path
    cpu_keep_ = static_cast<int>(env::integer("TONA_CUDA_CPU_KEEP", w_.experts_pinned() ? kKeepAuto : -1));
    cuda_check(cudaEventCreateWithFlags(&ev_route_, cudaEventDisableTiming), "ev_route");
    ev_moe_done_.resize(h_.n_layer, nullptr);
    ev_fill_done_.resize(h_.n_layer, nullptr);
    caches_.reserve(h_.n_layer);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        cuda_check(cudaEventCreateWithFlags(&ev_moe_done_[l], cudaEventDisableTiming), "ev_moe");
        cuda_check(cudaEventCreateWithFlags(&ev_fill_done_[l], cudaEventDisableTiming), "ev_fill");
        caches_.emplace_back(static_cast<int>(h_.n_expert), w_.slots_per_layer());
    }
    const size_t B = backend::BMAX;
    const size_t nu = h_.n_expert_used;
    const size_t d = h_.d;
    work_cap_ = B * nu;
    h_exp_ids_.alloc(work_cap_ * sizeof(int));
    h_exp_w_.alloc(work_cap_ * sizeof(float));
    h_xq_.alloc(B * d);
    h_xmeta_.alloc(B * (d / 32) * sizeof(cpu::Q8Meta));
    h_work_.alloc(3 * work_cap_ * sizeof(int));
    h_cpu_fix_.alloc(B * d * sizeof(int64_t));
    la_.init(B, h_.n_expert);
    pf_max_ = static_cast<int>(env::integer("TONA_CUDA_PREFETCH", kPrefetchOrnith));
    if (env::integer("TONA_CUDA_PREFETCH_GATE", 1) == 0) pf_gate_.disable();
    pf_rank_ = static_cast<int>(env::integer("TONA_CUDA_PREFETCH_RANK", 8));
    pf_mask_.assign(h_.n_expert, 0);
    pf_seen_.assign(h_.n_expert, 0);

    d_work_.alloc(3 * work_cap_ * sizeof(int));
    d_cpu_fix_.alloc(B * d * sizeof(int64_t));
    dev_bytes_ = d_work_.bytes() + d_cpu_fix_.bytes();
    pinned_mask_.assign(h_.n_expert, 0);
    miss_pos_.assign(h_.n_expert, -1);
    promoter_.init(h_.n_expert);
    if (cpu_keep_ == kKeepAuto) calibrate_share();
}

OffloadEngine::~OffloadEngine() {
    (void)cudaStreamSynchronize(copy_stream_.get());
    if (ev_route_) cudaEventDestroy(ev_route_);
    for (cudaEvent_t e : ev_moe_done_)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : ev_fill_done_)
        if (e) cudaEventDestroy(e);
}

void OffloadEngine::copy_route_d2h(const int* d_exp_ids, const float* d_exp_w, const int8_t* d_xq, const void* d_xmeta,
                                   int nb, cudaStream_t compute_st) {
    const size_t nu = static_cast<size_t>(nb) * h_.n_expert_used;
    const size_t d = h_.d;
    cuda_check(cudaMemcpyAsync(h_exp_ids_.as<int>(), d_exp_ids, nu * sizeof(int), cudaMemcpyDeviceToHost, compute_st),
               "d2h exp_ids");
    cuda_check(cudaMemcpyAsync(h_exp_w_.as<float>(), d_exp_w, nu * sizeof(float), cudaMemcpyDeviceToHost, compute_st),
               "d2h exp_w");
    cuda_check(
        cudaMemcpyAsync(h_xq_.as<int8_t>(), d_xq, static_cast<size_t>(nb) * d, cudaMemcpyDeviceToHost, compute_st),
        "d2h xq");
    cuda_check(
        cudaMemcpyAsync(h_xmeta_.as<cpu::Q8Meta>(), d_xmeta, static_cast<size_t>(nb) * (d / 32) * sizeof(cpu::Q8Meta),
                        cudaMemcpyDeviceToHost, compute_st),
        "d2h xmeta");
    cuda_check(cudaEventRecord(ev_route_, compute_st), "record ev_route");
}

void OffloadEngine::wait_promoted(uint32_t l, cudaStream_t compute_st) { wait_fill(compute_st, ev_fill_done_[l]); }

void OffloadEngine::plan_layer(uint32_t l, int nb, LayerWorkPlan& plan, cudaStream_t compute_st) {
    route_wait_.measure([&] { cuda_check(cudaEventSynchronize(ev_route_), "sync ev_route"); });
    pf_gate_.tick(l, nb, steady_ms());
    const int nu = static_cast<int>(h_.n_expert_used);
    const int* ids = h_exp_ids_.as<int>();
    const float* ew = h_exp_w_.as<float>();
    int* tmap = h_work_.as<int>();
    int* g_slots = tmap + work_cap_;
    int* g_xidx = tmap + 2 * work_cap_;
    LruCache& cache = caches_[l];
    trace_route(l, nb, nu, ids, cache, la_.candidates(l, nb));
    la_.observe(l, nb, nu, ids, cache);

    std::fill(pinned_mask_.begin(), pinned_mask_.end(), 0);
    plan.n_gpu_work = 0;
    plan.cpu_exps.clear();
    plan.fill_exps.clear();
    plan.fill_slots.clear();

    // Map missed expert_id -> index in plan.cpu_exps
    std::fill(miss_pos_.begin(), miss_pos_.end(), -1);
    const auto miss0 = stats_.misses;
    for (int b = 0; b < nb; ++b) {
        for (int k = 0; k < nu; ++k) {
            const int e = ids[b * nu + k];
            const int slot = cache.lookup(e);
            if (slot >= 0) {
                pinned_mask_[e] = 1;
                cache.touch_slot(slot);
                const int widx = plan.n_gpu_work++;
                g_slots[widx] = slot;
                g_xidx[widx] = b;
                tmap[b * nu + k] = widx;
                ++stats_.hits;
            } else {
                tmap[b * nu + k] = -1;
                ++stats_.misses;
                if (miss_pos_[e] < 0) {
                    miss_pos_[e] = static_cast<int>(plan.cpu_exps.size());
                    plan.cpu_exps.push_back(e);
                }
            }
        }
    }

    mark_hit_work(plan, compute_st, ev_fill_done_[l]);
    const int n_miss = static_cast<int>(plan.cpu_exps.size());
    price_.plan();
    int keep = choose_keep(cpu_keep_, live_share(), n_miss, tokens_per_miss(stats_.misses - miss0, n_miss), nb);
    if (cpu_keep_ == kKeepAuto && keep == 0 && n_miss > 0 && price_.probe_due()) {
        keep = 1;
        price_.probed();
    }  // measure the CPU again
    if (keep >= 0 && n_miss > keep) promote_misses(l, nb, nu, keep, plan);
    fill_cpu_weights(ids, ew, miss_pos_, nb, nu, plan);
    stats_.cpu_experts += plan.n_cpu_exps;
    // Refill empty slots (e.g. tail layer borrowed by prefill) rapidly on copy_stream_ without stalling compute.
    const int eff_fill_k = cache.has_empty() ? std::max(fill_k_, 8) : fill_k_;
    choose_lru_fills(cache, eff_fill_k, plan.cpu_exps, pinned_mask_, plan);

    prefetch_next(l, nb);

    // Single packed H2D copy for (tok_map, gpu_slots, gpu_xidx) cuts 2 driver calls per layer.
    cuda_check(cudaMemcpyAsync(d_work_.raw(), h_work_.as<int>(), 3 * work_cap_ * sizeof(int), cudaMemcpyHostToDevice,
                               compute_st),
               "h2d work");
}

void OffloadEngine::prefetch_next(uint32_t l, int nb) {
    la_.receive(l, nb);
    if (!prefetch_active() || l + 1 >= h_.n_layer) return;
    const int* cand = la_.candidates(l + 1, nb);
    if (cand == nullptr) return;
    LruCache& nc = caches_[l + 1];
    constexpr int kK = Lookahead::kK;
    // The wider top of the prediction is protected from eviction, the narrow top is what is copied
    std::fill(pf_mask_.begin(), pf_mask_.end(), 0);
    std::fill(pf_seen_.begin(), pf_seen_.end(), 0);
    for (int i = 0; i < nb * kK; ++i) pf_mask_[cand[i]] = 1;
    const DevMoe& dm = w_.layers()[l + 1].moe;
    const HostLayerExps& he = w_.layers()[l + 1].host_exps;
    int issued = 0;
    for (int r = 0; r < pf_rank_ && issued < pf_max_; ++r) {
        for (int b = 0; b < nb && issued < pf_max_; ++b) {
            const int e = cand[b * kK + r];
            if (pf_seen_[e] || nc.lookup(e) >= 0) continue;
            pf_seen_[e] = 1;
            const int slot = nc.pick_victim(pf_mask_);
            if (slot < 0) return;
            copy_expert_gud(dm, he, e, slot, copy_stream_.get());
            nc.install(slot, e);
            ++issued;
        }
    }
    if (issued == 0) return;
    stats_.prefetched += issued;
    stats_.upload_bytes += static_cast<double>(issued) * static_cast<double>(he.gate_eb + he.up_eb + he.down_eb);
    cuda_check(cudaEventRecord(ev_fill_done_[l + 1], copy_stream_.get()), "prefetch event");
}

void OffloadEngine::calibrate_share() {
    const HostLayerExps& he = w_.layers()[0].host_exps;
    DevBuf scratch(static_cast<size_t>(he.gate_eb + he.up_eb + he.down_eb));
    cudaStream_t cst = copy_stream_.get();
    std::memset(h_xq_.as<int8_t>(), 0, h_xq_.bytes());
    std::memset(h_xmeta_.as<cpu::Q8Meta>(), 0, h_xmeta_.bytes());
    share_ = measure_share(
        [&](int i) {
            const int64_t e = i % static_cast<int64_t>(h_.n_expert);
            uint8_t* d = scratch.as<uint8_t>();
            cuda_check(cudaMemcpyAsync(d, he.gate + e * he.gate_eb, he.gate_eb, cudaMemcpyHostToDevice, cst),
                       "calibrate gate");
            cuda_check(cudaMemcpyAsync(d + he.gate_eb, he.up + e * he.up_eb, he.up_eb, cudaMemcpyHostToDevice, cst),
                       "calibrate up");
            cuda_check(cudaMemcpyAsync(d + he.gate_eb + he.up_eb, he.down + e * he.down_eb, he.down_eb,
                                       cudaMemcpyHostToDevice, cst),
                       "calibrate down");
        },
        [&](int n, int nb, int t) {
            LayerWorkPlan lp;
            for (int i = 0; i < n; ++i) lp.cpu_exps.push_back(i);
            lp.n_cpu_exps = n;
            calibration_weights(lp, n, nb, t);
            run_cpu_misses(0, nb, lp);
        },
        cst);
    stats_.cpu_s = 0.0;
    log_share("qwen35", share_);
}

void OffloadEngine::promote_misses(uint32_t l, int nb, int nu, int keep, LayerWorkPlan& plan) {
    const DevMoe& dm = w_.layers()[l].moe;
    const HostLayerExps& he = w_.layers()[l].host_exps;
    cudaStream_t cst = copy_stream_.get();
    int* tmap = h_work_.as<int>();
    const PromoteView view{caches_[l],           pinned_mask_, miss_pos_, h_exp_ids_.as<int>(), tmap, tmap + work_cap_,
                           tmap + 2 * work_cap_, nb,           nu};
    const int moved = promoter_.run(view, keep, plan, [&](int e, int slot) { copy_expert_gud(dm, he, e, slot, cst); });
    stats_.promoted += moved;
    stats_.upload_bytes += static_cast<double>(moved) * static_cast<double>(he.gate_eb + he.up_eb + he.down_eb);
    if (moved > 0) cuda_check(cudaEventRecord(ev_fill_done_[l], cst), "promote event");
}

void OffloadEngine::run_cpu_misses(uint32_t l, int nb, const LayerWorkPlan& plan) {
    if (plan.n_cpu_exps == 0) return;
    const auto t0 = Clock::now();
    const HostLayerExps& he = w_.layers()[l].host_exps;
    cpu_ew_.resize(plan.n_cpu_exps);
    for (int i = 0; i < plan.n_cpu_exps; ++i) {
        const int e = plan.cpu_exps[i];
        cpu_ew_[i] = {he.t_gate,
                      he.t_up,
                      he.t_down,
                      he.gate + static_cast<int64_t>(e) * he.gate_eb,
                      he.up + static_cast<int64_t>(e) * he.up_eb,
                      he.down + static_cast<int64_t>(e) * he.down_eb};
    }
    const cpu::FfnArgs args{cpu_ew_,
                            static_cast<int64_t>(h_.d),
                            static_cast<int64_t>(h_.expert_ff),
                            h_xq_.as<int8_t>(),
                            h_xmeta_.as<cpu::Q8Meta>(),
                            nb,
                            plan.cpu_w.data()};
    cpu::experts_ffn_fix(args, h_cpu_fix_.as<int64_t>(), cpu_scratch_);
    stats_.cpu_s += std::chrono::duration<double>(Clock::now() - t0).count();
    price_.observe(1000.0 * std::chrono::duration<double>(Clock::now() - t0).count(),
                   base_share().cpu_call(plan.n_cpu_exps, tokens_per_miss(pairs_of(plan.cpu_w), plan.n_cpu_exps), nb));
}

void OffloadEngine::finish_layer(uint32_t l, int nb, const LayerWorkPlan& plan, cudaStream_t compute_st) {
    cuda_check(cudaEventRecord(ev_moe_done_[l], compute_st), "record ev_moe_done");
    if (plan.n_cpu_exps > 0) {
        const size_t bytes = static_cast<size_t>(nb) * h_.d * sizeof(int64_t);
        cuda_check(
            cudaMemcpyAsync(d_cpu_fix_.raw(), h_cpu_fix_.as<int64_t>(), bytes, cudaMemcpyHostToDevice, compute_st),
            "h2d cpu_fix");
    }
    if (plan.fill_exps.empty()) return;

    cudaStream_t cst = copy_stream_.get();
    cuda_check(cudaStreamWaitEvent(cst, ev_moe_done_[l], 0), "copy wait moe");
    const DevMoe& dm = w_.layers()[l].moe;
    const HostLayerExps& he = w_.layers()[l].host_exps;
    for (size_t i = 0; i < plan.fill_exps.size(); ++i) {
        const int e = plan.fill_exps[i];
        const int slot = plan.fill_slots[i];
        cuda_check(
            cudaMemcpyAsync(dm.gate_exps.mut_ptr() + static_cast<int64_t>(slot) * he.gate_eb,
                            he.gate + static_cast<int64_t>(e) * he.gate_eb, he.gate_eb, cudaMemcpyHostToDevice, cst),
            "fill gate");
        cuda_check(cudaMemcpyAsync(dm.up_exps.mut_ptr() + static_cast<int64_t>(slot) * he.up_eb,
                                   he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb, cudaMemcpyHostToDevice, cst),
                   "fill up");
        cuda_check(
            cudaMemcpyAsync(dm.down_exps.mut_ptr() + static_cast<int64_t>(slot) * he.down_eb,
                            he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb, cudaMemcpyHostToDevice, cst),
            "fill down");
        caches_[l].install(slot, e);
        stats_.fills += 1;
        stats_.upload_bytes += static_cast<double>(he.gate_eb + he.up_eb + he.down_eb);
    }
    cuda_check(cudaEventRecord(ev_fill_done_[l], cst), "record ev_fill_done");
}

void OffloadEngine::sync_copies() { copy_stream_.sync(); }

void OffloadEngine::evict_tail_layers(int n_tail) {
    sync_copies();
    const int nl = static_cast<int>(caches_.size());
    const int first = std::max(0, nl - n_tail);
    for (int l = first; l < nl; ++l) caches_[l].invalidate_all();
}

}  // namespace tona::cuda
