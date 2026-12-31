// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Offload coordinator implementation for Kolibri 1.1 MoE layers on CUDA.
#include "backends/cuda/models/kolibri1/offload.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#include "base/env.h"

namespace tona::cuda::kolibri {

namespace {

void choose_kolibri_fills(const LruCache& cache, int fill_k, const std::vector<int>& cpu_exps,
                          std::vector<uint8_t>& pinned_mask, LayerWorkPlan& plan) {
    std::vector<uint8_t> taken(static_cast<size_t>(cache.n_slots()), 0);
    for (int e : cpu_exps) {
        if (static_cast<int>(plan.fill_exps.size()) >= fill_k) break;
        const int victim = cache.pick_victim(pinned_mask, &taken);
        if (victim < 0) break;
        taken[victim] = 1;
        const int old_e = cache.slot_expert(victim);
        if (old_e >= 0) pinned_mask[old_e] = 1;
        plan.fill_exps.push_back(e);
        plan.fill_slots.push_back(victim);
    }
}

}  // namespace

KolibriOffload::KolibriOffload(const KolibriWeights& w, const Kolibri1Hparams& h) : w_(w), h_(h) {
    fill_k_ = static_cast<int>(std::clamp<int64_t>(env::integer("TONA_CUDA_FILL_K", 2), 0, 8));
    work_cap_ = static_cast<size_t>(backend::BMAX) * h_.n_expert_used;
    const size_t n_moe = h_.n_layer - h_.n_dense;
    caches_.resize(n_moe);
    ev_moe_done_.resize(n_moe);
    ev_fill_done_.resize(n_moe);
    for (size_t i = 0; i < n_moe; ++i) {
        caches_[i].reset(static_cast<int>(h_.n_expert), w_.slots_per_layer());
    }
    const size_t xq_b = static_cast<size_t>(backend::BMAX) * h_.d;
    const size_t xm_b = static_cast<size_t>(backend::BMAX) * (h_.d / 32) * sizeof(cpu::Q8Meta);
    h_ids_.alloc(work_cap_ * sizeof(int));
    h_w_.alloc(work_cap_ * sizeof(float));
    h_xq_.alloc(xq_b);
    h_xm_.alloc(xm_b);
    h_work_.alloc(3 * work_cap_ * sizeof(int));
    d_work_.alloc(3 * work_cap_ * sizeof(int));
    const size_t fix_b = static_cast<size_t>(backend::BMAX) * h_.d * sizeof(int64_t);
    h_cpu_fix_.alloc(fix_b);
    d_cpu_fix_.alloc(fix_b);
    dev_bytes_ = d_work_.bytes() + d_cpu_fix_.bytes();
    pinned_mask_.assign(h_.n_expert, 0);
}

KolibriOffload::~KolibriOffload() { (void)cudaStreamSynchronize(copy_stream_.get()); }

void KolibriOffload::copy_route_d2h(const int* d_ids, const float* d_w, const int8_t* d_xq, const void* d_xm, int nb,
                                    cudaStream_t compute_st) {
    const size_t nu = static_cast<size_t>(nb) * h_.n_expert_used;
    cuda_check(cudaMemcpyAsync(h_ids_.as<int>(), d_ids, nu * sizeof(int), cudaMemcpyDeviceToHost, compute_st),
               "kolibri ids d2h");
    cuda_check(cudaMemcpyAsync(h_w_.as<float>(), d_w, nu * sizeof(float), cudaMemcpyDeviceToHost, compute_st),
               "kolibri w d2h");
    cuda_check(
        cudaMemcpyAsync(h_xq_.as<int8_t>(), d_xq, static_cast<size_t>(nb) * h_.d, cudaMemcpyDeviceToHost, compute_st),
        "kolibri xq d2h");
    cuda_check(cudaMemcpyAsync(h_xm_.as<uint8_t>(), d_xm, static_cast<size_t>(nb) * (h_.d / 32) * sizeof(cpu::Q8Meta),
                               cudaMemcpyDeviceToHost, compute_st),
               "kolibri xm d2h");
    cuda_check(cudaEventRecord(ev_route_, compute_st), "kolibri rec ev_route");
}

void KolibriOffload::plan_layer(uint32_t l, int nb, LayerWorkPlan& plan, cudaStream_t compute_st) {
    cuda_check(cudaEventSynchronize(ev_route_), "kolibri sync ev_route");
    const int ord = w_.layers()[l].moe_ord;
    LruCache& cache = caches_[ord];
    const int nu = static_cast<int>(h_.n_expert_used);
    const int* ids = h_ids_.as<int>();
    const float* ws = h_w_.as<float>();

    plan.n_gpu_work = 0;
    plan.n_hit_work = 0;
    plan.n_cpu_exps = 0;
    plan.cpu_exps.clear();
    plan.cpu_w.clear();
    plan.fill_exps.clear();
    plan.fill_slots.clear();
    std::fill(pinned_mask_.begin(), pinned_mask_.end(), 0);

    int* tok_map = h_work_.as<int>();
    int* gpu_slots = tok_map + work_cap_;
    int* gpu_xidx = gpu_slots + work_cap_;

    for (int b = 0; b < nb; ++b) {
        for (int k = 0; k < nu; ++k) {
            const int e = ids[b * nu + k];
            const int s = cache.lookup(e);
            if (s >= 0) {
                cache.touch_slot(s);
                pinned_mask_[e] = 1;
                const int wi = plan.n_gpu_work++;
                tok_map[b * nu + k] = wi;
                gpu_slots[wi] = s;
                gpu_xidx[wi] = b;
                ++stats_.hits;
            } else {
                tok_map[b * nu + k] = -1;
                ++stats_.misses;
                auto it = std::find(plan.cpu_exps.begin(), plan.cpu_exps.end(), e);
                if (it == plan.cpu_exps.end()) plan.cpu_exps.push_back(e);
            }
        }
    }
    plan.n_hit_work = plan.n_gpu_work;
    plan.n_cpu_exps = static_cast<int>(plan.cpu_exps.size());
    if (plan.n_cpu_exps > 0) {
        plan.cpu_w.assign(static_cast<size_t>(nb) * plan.n_cpu_exps, 0.0f);
        for (int b = 0; b < nb; ++b) {
            for (int k = 0; k < nu; ++k) {
                if (tok_map[b * nu + k] >= 0) continue;
                const int e = ids[b * nu + k];
                for (int ci = 0; ci < plan.n_cpu_exps; ++ci) {
                    if (plan.cpu_exps[ci] == e) plan.cpu_w[b * plan.n_cpu_exps + ci] += ws[b * nu + k];
                }
            }
        }
    }
    choose_kolibri_fills(cache, fill_k_, plan.cpu_exps, pinned_mask_, plan);
    cuda_check(cudaStreamWaitEvent(compute_st, ev_fill_done_[ord], 0), "kolibri wait ev_fill");
    cuda_check(cudaMemcpyAsync(d_work_.as<int>(), h_work_.as<int>(), 3 * work_cap_ * sizeof(int),
                               cudaMemcpyHostToDevice, compute_st),
               "kolibri work h2d");
}

void KolibriOffload::run_cpu_misses(uint32_t l, int nb, const LayerWorkPlan& plan) {
    if (plan.n_cpu_exps == 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    const KolibriHostMoeExps& he = w_.layers()[l].moe.host_exps;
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
                            h_xm_.as<cpu::Q8Meta>(),
                            nb,
                            plan.cpu_w.data()};
    cpu::experts_ffn_fix(args, h_cpu_fix_.as<int64_t>(), cpu_scratch_);
    const auto t1 = std::chrono::steady_clock::now();
    stats_.cpu_experts += plan.n_cpu_exps;
    stats_.cpu_s += std::chrono::duration<double>(t1 - t0).count();
}

void KolibriOffload::copy_cpu_fix_h2d(int nb, const LayerWorkPlan& plan, cudaStream_t compute_st) {
    if (plan.n_cpu_exps == 0) return;
    const size_t bytes = static_cast<size_t>(nb) * h_.d * sizeof(int64_t);
    cuda_check(
        cudaMemcpyAsync(d_cpu_fix_.as<int64_t>(), h_cpu_fix_.as<int64_t>(), bytes, cudaMemcpyHostToDevice, compute_st),
        "kolibri cpu_fix h2d");
}

void KolibriOffload::schedule_fills(uint32_t l, const LayerWorkPlan& plan, cudaStream_t compute_st) {
    const int ord = w_.layers()[l].moe_ord;
    cuda_check(cudaEventRecord(ev_moe_done_[ord], compute_st), "kolibri rec ev_moe");
    if (plan.fill_exps.empty()) return;
    cuda_check(cudaStreamWaitEvent(copy_stream_.get(), ev_moe_done_[ord], 0), "kolibri copy wait moe");
    const KolibriDevMoe& dm = w_.layers()[l].moe;
    const KolibriHostMoeExps& he = dm.host_exps;
    for (size_t i = 0; i < plan.fill_exps.size(); ++i) {
        const int e = plan.fill_exps[i];
        const int s = plan.fill_slots[i];
        cuda_check(cudaMemcpyAsync(dm.gate_exps.mut_ptr() + static_cast<int64_t>(s) * he.gate_eb,
                                   he.gate + static_cast<int64_t>(e) * he.gate_eb, he.gate_eb, cudaMemcpyHostToDevice,
                                   copy_stream_.get()),
                   "kolibri fill gate");
        cuda_check(cudaMemcpyAsync(dm.up_exps.mut_ptr() + static_cast<int64_t>(s) * he.up_eb,
                                   he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb, cudaMemcpyHostToDevice,
                                   copy_stream_.get()),
                   "kolibri fill up");
        cuda_check(cudaMemcpyAsync(dm.down_exps.mut_ptr() + static_cast<int64_t>(s) * he.down_eb,
                                   he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb, cudaMemcpyHostToDevice,
                                   copy_stream_.get()),
                   "kolibri fill down");
        caches_[ord].install(s, e);
        ++stats_.fills;
        stats_.upload_bytes += static_cast<double>(he.gate_eb + he.up_eb + he.down_eb);
    }
    cuda_check(cudaEventRecord(ev_fill_done_[ord], copy_stream_.get()), "kolibri rec ev_fill");
}

void KolibriOffload::sync_copies() { copy_stream_.sync(); }

void KolibriOffload::reset_caches() {
    (void)cudaStreamSynchronize(copy_stream_.get());
    for (auto& c : caches_) c.invalidate_all();
}

void KolibriOffload::evict_layers(int first, int count) {
    (void)cudaStreamSynchronize(copy_stream_.get());
    for (int l = first; l < first + count && l < static_cast<int>(w_.layers().size()); ++l) {
        const int ord = w_.layers()[static_cast<size_t>(l)].moe_ord;
        if (ord >= 0) caches_[static_cast<size_t>(ord)].invalidate_all();
    }
}

}  // namespace tona::cuda::kolibri
