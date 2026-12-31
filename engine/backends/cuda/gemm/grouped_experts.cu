// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>

#include "backends/cuda/gemm/grouped_experts.h"
#include "backends/cuda/kernels/ik_expert_gemm.h"
#include "base/env.h"

namespace tona::cuda {

GroupedExperts::~GroupedExperts() {
    for (cudaEvent_t e : ev_)
        if (e) cudaEventDestroy(e);
}

void GroupedExperts::init(size_t max_entries, size_t max_eff, size_t n_expert, void* scratch, size_t scratch_bytes) {
    const size_t act_bytes = max_entries * max_eff * sizeof(__half);
    if (scratch && scratch_bytes >= act_bytes)
        act_.bind(scratch, act_bytes);
    else
        act_.alloc(act_bytes);
    tasks_cap_ = max_entries / 32 + n_expert + 64;
    if (mapped_) {
        tasks_host_.alloc_mapped(kRegions * tasks_cap_ * sizeof(IkGemmTask));
    } else {
        tasks_dev_.alloc(tasks_cap_ * sizeof(IkGemmTask));
        tasks_host_.alloc(kRegions * tasks_cap_ * sizeof(IkGemmTask));
    }
    for (cudaEvent_t& e : ev_) cuda_check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "gx ev");
}

bool GroupedExperts::supported(const GxWeights& w, const GxShape& s) {
    const bool mixed = gx_mixed_up(w);
    const int cols_gu = (w.gate && !mixed) ? 32 : 64;
    const bool up_ok = !mixed || ik_gemm_supported(w.type_u);
    return ik_gemm_supported(w.type_gu) && up_ok && ik_gemm_supported(w.type_d) && s.d_in % kIkGemmBk == 0 &&
           s.eff % kIkGemmBk == 0 && s.eff % cols_gu == 0 && s.d_out % 64 == 0;
}

// The tiles of the experts of a call: (slot, first entry, first row of the tile, rows)
bool GroupedExperts::build_tasks(const GxCall& c, int bm, IkGemmTask* tasks, size_t& n) const {
    for (const auto& [e, slot] : *c.experts) {
        const int cnt = (*c.counts)[e], off = (*c.offsets)[e];
        for (int m0 = 0; m0 < cnt; m0 += bm) {
            if (n >= tasks_cap_) return false;
            tasks[n++] = {slot, off, m0, std::min(bm, cnt - m0)};
        }
    }
    return true;
}

namespace {

bool launch_gate_up(const GxCall& c, const IkxArgs& a, int bm, int nt, cudaStream_t st) {
    if (c.w.gate && gx_mixed_up(c.w)) {
        IkxArgs au = a;
        au.w = c.w.up, au.w2 = nullptr;
        au.row_bytes = c.w.row_u > 0 ? c.w.row_u : c.w.row_gu;
        au.exp_bytes = c.w.eb_u > 0 ? c.w.eb_u : c.w.eb_gu;
        return ikx_launch_silu_only(c.w.type_gu, bm, a, nt, st) && ikx_launch_mul_act(c.w.type_u, bm, au, nt, st);
    }
    return c.w.gate ? ikx_launch_silu(c.w.type_gu, bm, a, nt, st) : ikx_launch_relu2(c.w.type_gu, bm, a, nt, st);
}

}  // namespace

bool GroupedExperts::run(const GxCall& c, cudaStream_t st) {
    if (!ready() || !supported(c.w, c.shape)) return false;
    // Tokens per tile: the weights of an expert are decoded once per tile, so more entries per expert want taller tiles
    static const int forced = static_cast<int>(env::integer("TONA_CUDA_MOE_BM", 0));
    int total = 0, active = 0;
    for (const auto& [e, slot] : *c.experts) {
        (void)slot;
        total += (*c.counts)[e];
        active += (*c.counts)[e] > 0;
    }
    if (total <= 0) return true;
    if (static_cast<size_t>(total) * c.shape.eff * sizeof(__half) > act_.bytes()) return false;
    const int bm = c.bm ? c.bm : forced ? forced : (total >= 32 * active ? 64 : 32);
    // Two or more regions of the host task list: the copy of an earlier call may still be queued behind its kernels
    const int region = next_region_++ % kRegions;
    cuda_check(cudaEventSynchronize(ev_[region]), "gx region free");
    auto* tasks = tasks_host_.as<IkGemmTask>() + static_cast<size_t>(region) * tasks_cap_;
    size_t n = 0;
    if (!build_tasks(c, bm, tasks, n)) return false;
    IkGemmTask* tasks_gpu = tasks_dev_.as<IkGemmTask>();
    if (mapped_) {
        tasks_gpu = tasks_host_.dev_as<IkGemmTask>() + static_cast<size_t>(region) * tasks_cap_;
    } else {
        cuda_check(cudaMemcpyAsync(tasks_gpu, tasks, n * sizeof(IkGemmTask), cudaMemcpyHostToDevice, st), "gx tasks");
        cuda_check(cudaEventRecord(ev_[region], st), "gx ev record");
    }
    const GxShape& s = c.shape;
    IkxArgs a{};
    a.x = c.x16, a.xrow = c.all_idx, a.tasks = tasks_gpu, a.act = act_.as<__half>();
    a.w = c.w.gate ? c.w.gate : c.w.up, a.w2 = c.w.up, a.row_bytes = c.w.row_gu, a.exp_bytes = c.w.eb_gu;
    a.k = s.d_in, a.out_rows = s.eff;
    const int nt = static_cast<int>(n);
    const bool ok1 = launch_gate_up(c, a, bm, nt, st);
    IkxArgs b{};
    b.w = c.w.down, b.x = act_.as<__half>(), b.tasks = a.tasks, b.row_bytes = c.w.row_d;
    b.exp_bytes = c.w.eb_d, b.k = s.eff, b.out_rows = s.d_out, b.acc = c.moe_acc, b.weight = c.all_w;
    b.tok = c.all_idx;  // the activations of entry i are row i of act
    const bool ok2 = ikx_launch_scatter(c.w.type_d, bm, b, nt, st);
    // mapped: the host list is read by the kernels, so the region is free only after them
    if (mapped_) cuda_check(cudaEventRecord(ev_[region], st), "gx ev record");
    return ok1 && ok2;
}

}  // namespace tona::cuda
