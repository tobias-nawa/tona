// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How much of the KV cache (F16 or int8 rows) of the attention layers (Ornith, Bolt, Coder) sits in VRAM and how much
// in pinned host memory, and the context the host RAM then allows (host-testable, no CUDA). The planner and its policy
// are the ones of HIP (core/memory/kv_place.h): the first `hot` cells of every attention layer in VRAM, the kernels
// read the rest in place over PCIe. A context that fits VRAM whole keeps its plan, byte for byte (kAuto), so only a
// context that did not fit before changes, or that fits but leaves the experts less room than a token needs.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>

#include "backends/cuda/plan.h"
#include "core/memory/kv_place.h"
#include "core/memory/second_chat.h"
#include "models/context_floors.h"

namespace tona::cuda {

// The format of the cache (models/kv_int8.h for int8). int8 is the HIP row: 1.78 times fewer bytes, so 1.78 times more
// cells in the same VRAM and in the same PCIe time. The default is a decision of the quality gate of
// scripts/cuda-kv-split-check.sh (research/measurements/2026-12-22-cuda-kv-split.md).
inline constexpr bool kKvInt8Default = true;

enum class KvSplitMode {
    kOff,     // never split: a context that does not fit VRAM fails as before
    kAuto,    // split only when the whole cache does not fit VRAM next to the dense weights
    kAlways,  // split by the policy of the Ornith family at every context (frees VRAM for expert slots)
};

struct KvPlanOptions {
    KvSplitMode mode = KvSplitMode::kAuto;
    double vram_gb = -1.0;       // TONA_KV_VRAM_GB: the VRAM of the cache in GB (>= 0 sets the budget)
    bool int8 = kKvInt8Default;  // TONA_KV_FORMAT=int8|f16
    int64_t hot_cells = -1;      // cells of every layer in VRAM, by the cache rule (ornith_cache.h); < 0: by the policy
};

inline OffloadPlan& base_of(OffloadPlan& p) { return p; }

// What a model tells the split about its cache: the buffers that follow the hot head and the bytes of one cell of all
// layers of one sequence
struct KvShape {
    size_t n_main = 0;   // attention layers of all sequences (uniform rows), or one buffer per sequence
    size_t n_mtp = 0;    // MTP buffers that stay whole in VRAM
    size_t row = 0;      // bytes of one cell of one main buffer
    size_t seq_row = 0;  // bytes of one cell of all attention layers of one sequence
    size_t mtp_row = 0;  // bytes of one cell of an MTP buffer when it is not the main row (the MTP cache stays F16)
    int min_slots = 0;   // experts a token uses: fewer slots per layer than this and every token misses (0: no check)
};

namespace detail {

inline size_t saturating_sub(size_t a, size_t b) { return a > b ? a - b : 0; }

// Host RAM the cold cells may take: free RAM (and the TONA_RAM_GB limit) less the headroom kept for the system
inline size_t kv_cold_ram_budget(const OffloadLimits& lim) {
    size_t avail = lim.free_ram_bytes;
    if (lim.ram_cap_bytes > 0) avail = std::min(avail, lim.ram_cap_bytes);
    return saturating_sub(avail, cuda_host_headroom_bytes(lim.total_ram_bytes, lim.priority));
}

// The limits for a given hot head: the context cut to what the RAM holds, the cold cells taken off the RAM that the
// expert pinning may use. Returns the pinned bytes of the cold cells.
inline size_t limits_for_head(const KvShape& sh, const OffloadLimits& lim, int64_t hot, size_t ram,
                              OffloadLimits& out) {
    constexpr size_t seqs = 1;  // the cold cells are the first conversation's: the others start in the hot head
    const backend::KvLayout lay{sh.n_main, 0, lim.max_ctx, sh.row};
    out = lim;
    out.kv_hot = hot;
    out.max_ctx = backend::max_ctx_for_cold_ram(lay, hot, ram, lim.max_ctx);
    const size_t cold = seqs * static_cast<size_t>(out.max_ctx - std::clamp<int64_t>(hot, 0, out.max_ctx)) * sh.seq_row;
    out.free_ram_bytes = saturating_sub(lim.free_ram_bytes, cold);
    if (lim.ram_cap_bytes > 0) out.ram_cap_bytes = std::max<size_t>(1, saturating_sub(lim.ram_cap_bytes, cold));
    return cold;
}

// Whether the cache is split at all: forced by a setting or by the cache rule's head (a head that holds the whole
// context is no split), or because the whole cache does not fit, or because it leaves the experts fewer slots than a
// token uses
inline bool wants_split(const KvShape& sh, const OffloadPlan& wb, const OffloadLimits& lim, const KvPlanOptions& opt) {
    if (opt.hot_cells >= lim.max_ctx) return false;
    const bool forced = opt.mode == KvSplitMode::kAlways || opt.vram_gb >= 0.0 || opt.hot_cells >= 0;
    const bool starved = sh.min_slots > 0 && !wb.resident && wb.slots_per_layer < sh.min_slots;
    return !wb.dense_fits || forced || starved;
}

}  // namespace detail

// A model's offload plan with the KV split: the plan of the whole cache when it fits (or the mode is kOff); otherwise
// the largest hot head that the policy budget and the VRAM after the dense weights hold, with the context cut to what
// the RAM holds. A plan that does not fit even with an empty head is returned as the whole-cache plan, so the error
// stays the one that names the VRAM missing. plan_fn(limits) is the model's own planner.
template <class Plan, class PlanFn>
Plan plan_kv_split(const KvShape& sh, const OffloadLimits& lim, const KvPlanOptions& opt, PlanFn&& plan_fn) {
    Plan whole = plan_fn(lim);
    const OffloadPlan& wb = base_of(whole);
    if (opt.mode == KvSplitMode::kOff || sh.n_main == 0 || lim.max_ctx <= 0) return whole;
    if (!detail::wants_split(sh, wb, lim, opt)) return whole;

    constexpr size_t seqs = 1;  // one conversation at the full context (core/memory/seq_kv_terms.h)
    const backend::KvLayout lay{sh.n_main, sh.n_mtp, lim.max_ctx, sh.row, sh.mtp_row};
    const size_t budget =
        opt.vram_gb >= 0.0
            ? static_cast<size_t>(opt.vram_gb * 1e9)
            : backend::KvSplit::default_budget(lay, static_cast<int64_t>(wb.usable_vram_bytes + lim.reserve_vram),
                                               static_cast<int64_t>(lim.reserve_vram), backend::kOrnithFamilyKvPolicy);
    // The MTP buffers never go to RAM on CUDA (plan_offload_vram counts them in the fixed VRAM): a budget below them
    // leaves no head, instead of a head that takes the whole budget with the MTP buffers allocated on top of it
    const backend::KvSplit split = backend::KvSplit::plan(lay, budget);
    int64_t hot = opt.hot_cells >= 0 ? opt.hot_cells / 256 * 256 : (split.mtp_host ? 0 : split.hot);
    const size_t ram = detail::kv_cold_ram_budget(lim);
    for (int round = 0; round < 3; ++round) {
        OffloadLimits head;
        const size_t cold = detail::limits_for_head(sh, lim, hot, ram, head);
        Plan p = plan_fn(head);
        OffloadPlan& pb = base_of(p);
        pb.kv_pinned_bytes = cold;
        if (pb.dense_fits) return p;
        // Still short of VRAM: take the missing bytes out of the head
        const size_t deficit = detail::saturating_sub(pb.fixed_vram_bytes, pb.usable_vram_bytes);
        const int64_t cells = static_cast<int64_t>((deficit + seqs * sh.seq_row - 1) / (seqs * sh.seq_row));
        if (hot <= 0) break;
        hot = std::max<int64_t>(0, (hot - cells) / 256 * 256);
    }
    return whole;
}

// The cells each further conversation reserves (lim.seq_step): the first KV step if a lone chat stays inside the loss
// budget with it, else half, else none and the others take turns (core/memory/second_chat.h). Logs which case holds.
// plan_fn(limits) is the model's own planner; step_ms is its price by slots, null while no curve is measured.
template <class PlanFn>
backend::SecondChat choose_seq_step(OffloadLimits& lim, PlanFn&& plan_fn, const std::function<double(int)>& step_ms,
                                    double budget, bool log = true) {
    if (lim.seqs <= 1) return {lim.seq_step};
    // A reserve that moves the lone chat's KV off the card (a split the lone chat would not have) is no reserve: the
    // lone chat keeps the placement it has alone
    int64_t hot_alone = -1;
    const auto slots_of = [&](int64_t step) {
        OffloadLimits l = lim;
        l.seq_step = step;
        auto p = plan_fn(l);
        const OffloadPlan& b = base_of(p);
        if (step == 0) hot_alone = b.kv_hot;
        return b.dense_fits && b.kv_hot == hot_alone ? b.slots_per_layer : 0;
    };
    const backend::SecondChat c = backend::choose_second_chat(slots_of, step_ms, budget, lim.seq_step);
    lim.seq_step = c.step;
    if (log)
        std::fprintf(stderr, "second chat: %s (reserve %lld cells; a lone chat keeps %d of %d slots per layer)\n",
                     backend::second_chat_text(c), static_cast<long long>(c.step), slots_of(c.step), slots_of(0));
    return c;
}

// The Ornith family (qwen35moe): attention layers of equal rows, an MTP layer per sequence
inline OffloadPlan plan_offload_vram_split(const WeightPlan& wp, const Qwen35Hparams& h, const SeqLayout& sl,
                                           const OffloadLimits& lim, const KvPlanOptions& opt = {}) {
    const KvShape sh{static_cast<size_t>(sl.n_attn),
                     (lim.enable_mtp && wp.mtp > 0) ? size_t{1} : 0,
                     sl.kv_k_one() + sl.kv_v_one(),
                     sl.kv_row(),
                     2 * sl.kv_half_one,
                     static_cast<int>(h.n_expert_used)};
    return plan_kv_split<OffloadPlan>(sh, lim, opt,
                                      [&](const OffloadLimits& l) { return plan_offload_vram(wp, h, sl, l); });
}

}  // namespace tona::cuda
