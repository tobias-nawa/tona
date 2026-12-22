// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How much of the F16 KV cache of the attention layers (Ornith, Bolt, Coder) sits in VRAM and how much in pinned host
// memory, and the context the host RAM then allows (host-testable, no CUDA). The planner and its policy are the ones of
// HIP (core/memory/kv_place.h): the first `hot` cells of every attention layer in VRAM, the kernels read the rest in
// place over PCIe. A context that fits VRAM whole keeps its plan, byte for byte (kAuto), so only a context that did not
// fit before changes.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "backends/cuda/plan.h"
#include "core/memory/kv_place.h"

namespace tona::cuda {

enum class KvSplitMode {
    kOff,     // never split: a context that does not fit VRAM fails as before
    kAuto,    // split only when the whole cache does not fit VRAM next to the dense weights
    kAlways,  // split by the policy of the Ornith family at every context (frees VRAM for expert slots)
};

struct KvPlanOptions {
    KvSplitMode mode = KvSplitMode::kAuto;
    double vram_gb = -1.0;  // TONA_KV_VRAM_GB: the VRAM of the cache in GB (>= 0 sets the budget)
};

namespace detail {

inline size_t saturating_sub(size_t a, size_t b) { return a > b ? a - b : 0; }

// Host RAM the cold cells may take: free RAM (and the TONA_RAM_GB limit) less the headroom kept for the system
inline size_t kv_cold_ram_budget(const OffloadLimits& lim) {
    size_t avail = lim.free_ram_bytes;
    if (lim.ram_cap_bytes > 0) avail = std::min(avail, lim.ram_cap_bytes);
    return saturating_sub(avail, cuda_host_headroom_bytes(lim.total_ram_bytes, lim.priority));
}

struct KvTry {
    OffloadLimits lim;
    OffloadPlan plan;
    size_t cold = 0;
};

// One plan for a given hot head: the context cut to what the RAM holds, the cold cells taken off the RAM that the
// expert pinning may use
inline KvTry try_kv_head(const WeightPlan& wp, const Qwen35Hparams& h, const SeqLayout& sl, const OffloadLimits& lim,
                         int64_t hot, size_t ram) {
    const backend::KvLayout lay{static_cast<size_t>(sl.n_attn) * static_cast<size_t>(std::max(1, lim.seqs)), 0,
                                lim.max_ctx, 2 * sl.kv_half_one};
    KvTry t;
    t.lim = lim;
    t.lim.kv_hot = hot;
    t.lim.max_ctx = backend::max_ctx_for_cold_ram(lay, hot, ram, lim.max_ctx);
    const backend::KvLayout fit{lay.n_main, 0, t.lim.max_ctx, lay.row};
    backend::KvSplit s;
    s.hot = hot;
    t.cold = s.cold_bytes(fit);
    t.lim.free_ram_bytes = saturating_sub(lim.free_ram_bytes, t.cold);
    if (lim.ram_cap_bytes > 0) t.lim.ram_cap_bytes = std::max<size_t>(1, saturating_sub(lim.ram_cap_bytes, t.cold));
    t.plan = plan_offload_vram(wp, h, sl, t.lim);
    t.plan.kv_pinned_bytes = t.cold;
    return t;
}

}  // namespace detail

// plan_offload_vram with the KV split: the plan of the whole cache when it fits (or the mode is kOff); otherwise the
// largest hot head that the policy budget and the VRAM after the dense weights hold, with the context cut to what the
// RAM holds. A plan that does not fit even with an empty head is returned as the whole-cache plan, so the error stays
// the one that names the VRAM missing.
inline OffloadPlan plan_offload_vram_split(const WeightPlan& wp, const Qwen35Hparams& h, const SeqLayout& sl,
                                           const OffloadLimits& lim, const KvPlanOptions& opt = {}) {
    OffloadPlan whole = plan_offload_vram(wp, h, sl, lim);
    if (opt.mode == KvSplitMode::kOff || sl.n_attn == 0 || lim.max_ctx <= 0) return whole;
    const bool forced = opt.mode == KvSplitMode::kAlways || opt.vram_gb >= 0.0;
    if (whole.dense_fits && !forced) return whole;

    const size_t n_main = static_cast<size_t>(sl.n_attn) * static_cast<size_t>(std::max(1, lim.seqs));
    const size_t layer_row = 2 * sl.kv_half_one;
    const size_t n_mtp = (lim.enable_mtp && wp.mtp > 0) ? static_cast<size_t>(std::max(1, lim.seqs)) : 0;
    const backend::KvLayout lay{n_main, n_mtp, lim.max_ctx, layer_row};
    const size_t usable = whole.usable_vram_bytes;
    const size_t budget =
        opt.vram_gb >= 0.0
            ? static_cast<size_t>(opt.vram_gb * 1e9)
            : backend::KvSplit::default_budget(lay, static_cast<int64_t>(usable + lim.reserve_vram),
                                               static_cast<int64_t>(lim.reserve_vram), backend::kOrnithFamilyKvPolicy);
    int64_t hot = backend::KvSplit::plan(lay, budget).hot;
    const size_t ram = detail::kv_cold_ram_budget(lim);
    for (int round = 0; round < 3; ++round) {
        detail::KvTry t = detail::try_kv_head(wp, h, sl, lim, hot, ram);
        if (t.plan.dense_fits) {
            t.plan.kv_hot = hot;
            return t.plan;
        }
        // Still short of VRAM: take the missing bytes out of the head
        const size_t deficit = detail::saturating_sub(t.plan.fixed_vram_bytes, t.plan.usable_vram_bytes);
        const int64_t cells = static_cast<int64_t>((deficit + n_main * layer_row - 1) / (n_main * layer_row));
        if (hot <= 0) break;
        hot = std::max<int64_t>(0, (hot - cells) / 256 * 256);
    }
    return whole;
}

}  // namespace tona::cuda
