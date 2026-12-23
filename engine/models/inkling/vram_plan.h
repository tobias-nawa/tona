// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure VRAM and MoE host-RAM expert offload planner for Inkling-2-Mini (shared across GPU backends):
// - Keeps the 100 % VRAM fast path whenever all routed experts + dense weights + DSpark + wanted KV + reserve fit.
// - On tighter GPUs (8 GB / 12 GB VRAM), keeps dense weights + DSpark + KV in VRAM and fills looped core layers
//   [loop_start..loop_end) to 100 % VRAM first (visited 3x/token = 75 % of MoE expert traffic; ik_llama.cpp #3077),
//   then distributes remaining VRAM expert slots across prelude and coda layers using exact per-layer byte sizes so
//   mixed-bpw GSQ-RCO checkpoints never overshoot the VRAM budget.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "models/context_floors.h"

namespace tona::inkling {

// kSmallestOfferedCtx (models/context_floors.h) is planned as KV before experts get VRAM, so a card that holds experts
// in host RAM still reaches the smallest offered step.
using ::tona::kSmallestOfferedCtx;

// Policy: the decode time a short chat may lose to get more context than the card holds beside all experts (the
// accepted loss of 2.9 % for more context). Expert slots that move to host RAM pay for the extra context with it.
inline constexpr double kContextLossShare = 0.029;
// Decode speed lost per unit of the share of the router's picks that go to experts in host RAM (HIP, gfx1200, drafter
// on): short prompts of 8 kinds, 12.6 % of the expert bytes missing in index order (so 12.6 % of the picks), 6.2 % less
// decode tok/s, so 0.49; the 16K prompt lost 3.8 % per pass (0.30), so the short chat is the case the rule protects.
// Measured 2026-12-23, research/measurements/2026-12-23-hip-vram-accounting.md. The missing experts were the
// outer layers' (visited once per token, 12 of the 48 visits): the value is per unit of the missing share of the expert
// bytes when the outer layers leave first, as the allocation does. CUDA: host_read_price.h gives its value.
inline constexpr double kLossPerMissingShare = 0.49;

struct VramBudget {
    int64_t free_vram = 0;           // free VRAM bytes (already capped by TONA_VRAM_GB if set)
    int64_t reserve = 0;             // desktop/safety reserve bytes
    int64_t non_expert_weights = 0;  // dense weights, norms, controllers, routers, output head
    int64_t expert_weights = 0;      // total routed MoE expert weights across all physical layers
    int64_t fixed_buffers = 0;       // chunk work buffers, local KV rings, conv states
    int64_t drafter_bytes = 0;       // optional DSpark drafter VRAM (0 when no drafter)
    int64_t bytes_per_pos = 0;       // global KV cache bytes per context position (all caches that grow with it)
    int64_t wanted_ctx = 0;          // requested context length
    int n_expert = 0;                // routed experts per physical layer (128 for Inkling-2-Mini)
    int64_t free_host_ram = 0;       // available host RAM bytes for offloaded experts (0 = unchecked)
    int n_layer = 24;                // total physical MoE layers
    int loop_start = 6;              // first looped core layer (inclusive)
    int loop_end = 18;               // last looped core layer (exclusive)
    // Optional exact total expert weight bytes per physical layer (length == n_layer). When populated, planning uses
    // per-layer expert costs directly so mixed-bpw GSQ-RCO layers never exceed exp_avail. When empty, falls back to a
    // uniform per-layer split of expert_weights.
    std::vector<int64_t> layer_expert_bytes;
    int64_t min_ctx_offered = kSmallestOfferedCtx;  // context planned before experts get VRAM (at most wanted_ctx)
    int64_t cap_bytes_per_pos = 0;                  // bytes per position the 25 % cache share counts; 0 = bytes_per_pos
    int64_t runtime_bytes = 0;  // device memory the runtime and loaded code objects hold beside our buffers
    bool auto_ctx = false;  // the user left the context on auto: plan_default_context sets it; false: wanted_ctx wins
    double loss_share = kContextLossShare;  // decode share a short chat may lose for more context
    double loss_per_missing_share =
        kLossPerMissingShare;  // decode loss per unit of the share of picks that go to host RAM
    // Exact form of the rule (host_read_price.h make_decode_loss): the decode share lost with `slots` experts of each
    // layer on the card, summed over the layers' visits and the picks that miss in each. When set, plan_default_context
    // uses it and loss_per_missing_share is not read.
    std::function<double(const std::vector<int>&)> decode_loss;
    // cold_share[n]: share of the router's picks on the n least picked experts of a layer (pick_order.h); empty:
    // every expert counts the same, so n experts take n / n_expert of the picks
    std::vector<double> cold_share = {};
};

struct VramPlan {
    int64_t max_ctx = 0;
    int vram_experts_per_layer = 0;  // average across layers; == n_expert on 100 % VRAM fast path
    std::vector<int> vram_experts;   // per physical layer (0..n_expert)
    int n_expert = 0;
    size_t vram_expert_bytes = 0;
    size_t host_expert_bytes = 0;
    bool offload() const {
        if (!vram_experts.empty()) {
            return std::any_of(vram_experts.begin(), vram_experts.end(), [&](int v) { return v < n_expert; });
        }
        return vram_experts_per_layer < n_expert;
    }
};

// True when the host RAM holds the experts left behind (free_host_ram 0: not checked)
inline bool host_ram_fits(size_t host_bytes, int64_t free_host_ram) {
    return host_bytes == 0 || free_host_ram <= 0 || (int64_t)host_bytes <= free_host_ram;
}

inline void check_host_ram(size_t host_bytes, int64_t free_host_ram) {
    if (!host_ram_fits(host_bytes, free_host_ram)) {
        throw std::runtime_error(
            std::format("Inkling: offloaded experts need {:.1f} GiB of host RAM, only {:.1f} GiB are available",
                        host_bytes / 1073741824.0, free_host_ram / 1073741824.0));
    }
}

// Distribute fit_slots individual expert slots across L physical layers (uniform expert size): looped core
// [core_start..core_end) fills to E first (3x traffic per token), then remaining slots split evenly across outer
// layers.
inline std::vector<int> allocate_core_first(int L, int E, int core_start, int core_end, int64_t fit_slots) {
    std::vector<int> out((size_t)L, 0);
    const int cs = std::clamp(core_start, 0, L);
    const int ce = std::clamp(core_end, cs, L);
    const int n_core = ce - cs;
    const int n_outer = L - n_core;
    const int64_t core_slots = std::min<int64_t>(fit_slots, (int64_t)n_core * E);
    if (n_core > 0 && core_slots > 0) {
        const int base = (int)(core_slots / n_core);
        const int rem = (int)(core_slots % n_core);
        for (int i = 0; i < n_core; i++)
            out[static_cast<size_t>(cs) + static_cast<size_t>(i)] = base + (i < rem ? 1 : 0);
    }
    const int64_t outer_slots = fit_slots - core_slots;
    if (n_outer > 0 && outer_slots > 0) {
        const int base = (int)(outer_slots / n_outer);
        const int rem = (int)(outer_slots % n_outer);
        int k = 0;
        for (int il = 0; il < L; il++) {
            if (il >= cs && il < ce) continue;
            out[(size_t)il] = base + (k < rem ? 1 : 0);
            k++;
        }
    }
    return out;
}

namespace detail {

inline void fill_group_exact(const std::vector<int>& group, int E, const std::vector<int64_t>& per_exp,
                             int64_t& rem_bytes, std::vector<int>& out) {
    bool progressed = true;
    while (progressed) {
        progressed = false;
        for (int il : group) {
            if (out[(size_t)il] >= E) continue;
            const int64_t cost = per_exp[(size_t)il];
            if (cost <= rem_bytes) {
                out[(size_t)il]++;
                rem_bytes -= cost;
                progressed = true;
            }
        }
    }
}

inline std::vector<int64_t> resolve_per_expert_bytes(const VramBudget& b, int L) {
    std::vector<int64_t> per((size_t)L, 0);
    if ((int)b.layer_expert_bytes.size() == L) {
        for (int il = 0; il < L; il++) {
            const int64_t lb = std::max<int64_t>(0, b.layer_expert_bytes[(size_t)il]);
            per[(size_t)il] = b.n_expert > 0 ? (lb + b.n_expert - 1) / b.n_expert : 0;
        }
        return per;
    }
    const int64_t total_slots = (int64_t)L * b.n_expert;
    const int64_t uniform = total_slots > 0 ? (b.expert_weights + total_slots - 1) / total_slots : 0;
    per.assign((size_t)L, uniform);
    return per;
}

}  // namespace detail

// Exact-byte core-first placement: fills looped core [core_start..core_end) evenly up to E within budget_bytes, then
// fills outer layers with whatever bytes remain. Guarantees sum_l(out[l] * per_exp[l]) <= budget_bytes.
inline std::vector<int> allocate_core_first_bytes(int L, int E, int core_start, int core_end,
                                                  const std::vector<int64_t>& per_exp, int64_t budget_bytes) {
    std::vector<int> out((size_t)L, 0);
    if (L <= 0 || E <= 0 || budget_bytes <= 0) return out;
    const int cs = std::clamp(core_start, 0, L);
    const int ce = std::clamp(core_end, cs, L);
    std::vector<int> core, outer;
    core.reserve((size_t)(ce - cs));
    outer.reserve((size_t)(L - (ce - cs)));
    for (int il = 0; il < L; il++) (il >= cs && il < ce ? core : outer).push_back(il);
    int64_t rem = budget_bytes;
    detail::fill_group_exact(core, E, per_exp, rem, out);
    detail::fill_group_exact(outer, E, per_exp, rem, out);
    return out;
}

// Total routed expert bytes of the budget (per-layer sizes when given)
inline int64_t expert_total_bytes(const VramBudget& b) {
    return (int)b.layer_expert_bytes.size() == std::max(1, b.n_layer)
               ? std::accumulate(b.layer_expert_bytes.begin(), b.layer_expert_bytes.end(), int64_t{0})
               : b.expert_weights;
}

namespace detail {

// Share of the router's picks on the x least picked experts of a layer (x between table entries is interpolated);
// without a table every expert counts the same, so x of n_expert experts take x / n_expert.
inline double cold_share_at(const std::vector<double>& table, int n_expert, double x) {
    if (table.size() < 2) return n_expert > 0 ? std::clamp(x / n_expert, 0.0, 1.0) : 0.0;
    const double top = (double)(table.size() - 1);
    const double c = std::clamp(x, 0.0, top);
    const size_t lo = (size_t)c, hi = std::min(lo + 1, table.size() - 1);
    return table[lo] + (table[hi] - table[lo]) * (c - (double)lo);
}

// How many more experts per layer may move to host RAM, beyond the n_base that are missing already, while the picks
// they take stay within pick_budget: the next coldest experts, found by bisection on the (monotone) table.
inline double extra_missing_experts(const VramBudget& b, double n_base, double pick_budget) {
    const double E = (double)b.n_expert;
    const double limit = cold_share_at(b.cold_share, b.n_expert, n_base) + pick_budget;
    double lo = n_base, hi = E;
    for (int i = 0; i < 40; i++) {
        const double mid = 0.5 * (lo + hi);
        (cold_share_at(b.cold_share, b.n_expert, mid) <= limit ? lo : hi) = mid;
    }
    return lo - n_base;
}

}  // namespace detail

namespace detail {

// "auto" with the exact loss: the largest context whose placement (the plan's own allocation, core layers first) loses
// at most loss_share of the decode speed that all experts resident have, and at least the base context (every expert
// resident, or the smallest offered context). The loss is monotone in the context, so a bisection finds it; the table
// of the picks enters once, in the loss of each layer's missing experts.
inline int64_t plan_exact_context(const VramBudget& b) {
    const int64_t row = b.bytes_per_pos;
    const int L = std::max(1, b.n_layer);
    const std::vector<int64_t> per_exp = resolve_per_expert_bytes(b, L);
    const int64_t avail =
        b.free_vram - b.reserve - b.runtime_bytes - b.non_expert_weights - b.fixed_buffers - b.drafter_bytes;
    const int64_t floor_ctx =
        std::max<int64_t>(std::min<int64_t>(b.wanted_ctx, 256), std::min(b.wanted_ctx, b.min_ctx_offered));
    const int64_t base_ctx = std::max(floor_ctx, (avail - expert_total_bytes(b)) / row);
    const int64_t cap = std::min(b.wanted_ctx, avail / row);
    if (cap <= base_ctx) return cap;
    auto loss_at = [&](int64_t ctx) {
        return b.decode_loss(allocate_core_first_bytes(L, b.n_expert, b.loop_start, b.loop_end, per_exp,
                                                       std::max<int64_t>(0, avail - ctx * row)));
    };
    // the speed may fall by loss_share against all experts resident; a card that loses more than that at the base
    // context keeps the base context (so the context never falls when memory grows)
    if (loss_at(base_ctx) > b.loss_share) return base_ctx;
    const double limit = b.loss_share;
    if (loss_at(cap) <= limit) return cap;
    int64_t lo = base_ctx, hi = cap;  // lo meets the limit, hi does not
    while (hi - lo > 1) {
        const int64_t mid = lo + (hi - lo) / 2;
        (loss_at(mid) <= limit ? lo : hi) = mid;
    }
    return lo;
}

}  // namespace detail

// The context of "auto": the context at which every expert still fits (at least the smallest offered context, which is
// planned first), plus the positions that the experts moved to host RAM pay for: the next coldest experts, as many as
// take at most loss_share / loss_per_missing_share of the router's picks, counted on top of the experts that are
// missing at that context already. Continuous and monotone in the free VRAM; wanted_ctx and the VRAM left after the
// dense weights cap it.
inline int64_t plan_default_context(const VramBudget& b) {
    const int64_t row = b.bytes_per_pos;
    if (b.decode_loss && row > 0 && b.n_expert > 0) return detail::plan_exact_context(b);
    if (row <= 0 || b.loss_per_missing_share <= 0.0 || b.n_expert <= 0) return b.wanted_ctx;
    const int64_t exp_total = expert_total_bytes(b);
    const int64_t avail =
        b.free_vram - b.reserve - b.runtime_bytes - b.non_expert_weights - b.fixed_buffers - b.drafter_bytes;
    const int64_t floor_ctx =
        std::max<int64_t>(std::min<int64_t>(b.wanted_ctx, 256), std::min(b.wanted_ctx, b.min_ctx_offered));
    const int64_t all_resident = (avail - exp_total) / row;
    const int64_t base_ctx = std::max(floor_ctx, all_resident);
    // experts per layer already missing at the base context (the card cannot hold them next to that many positions)
    const double resident =
        exp_total > 0 ? std::clamp((double)(avail - base_ctx * row) / (double)exp_total, 0.0, 1.0) : 1.0;
    const double n_base = (1.0 - resident) * (double)b.n_expert;
    const double more = detail::extra_missing_experts(b, n_base, b.loss_share / b.loss_per_missing_share);
    const int64_t paid = (int64_t)(more / (double)b.n_expert * (double)exp_total / (double)row);
    return std::min({b.wanted_ctx, avail / row, base_ctx + paid});
}

namespace detail {

// All routed experts stay in VRAM; the context is whatever the remaining VRAM holds, up to wanted_ctx.
inline VramPlan plan_all_in_vram(const VramBudget& b, int L, int64_t exp_total, int64_t fit_full) {
    VramPlan p;
    p.max_ctx = std::min(b.wanted_ctx, fit_full);
    p.vram_experts_per_layer = b.n_expert;
    p.vram_experts.assign((size_t)L, b.n_expert);
    p.n_expert = b.n_expert;
    p.vram_expert_bytes = (size_t)std::max<int64_t>(0, exp_total);
    p.host_expert_bytes = 0;
    return p;
}

// Dense weights + fixed buffers + drafter + KV stay in VRAM; routed experts fill the rest, looped core layers first.
// Throws when even min_ctx of KV does not fit; the caller checks that the host RAM holds the experts left behind.
inline VramPlan plan_offload(const VramBudget& b, int L, int64_t exp_total, int64_t usable, int64_t base_no_exp,
                             int64_t min_ctx) {
    const int64_t avail_offload = usable - base_no_exp;
    const int64_t fit_max = b.bytes_per_pos > 0 ? avail_offload / b.bytes_per_pos : b.wanted_ctx;
    // The smallest offered context comes first: its KV is planned before any expert gets VRAM (all experts in host RAM
    // is a valid plan). When even that does not fit next to the dense weights, the plan refuses.
    const int64_t floor_ctx = std::max(min_ctx, std::min(b.wanted_ctx, b.min_ctx_offered));
    if (fit_max < floor_ctx || b.n_expert <= 0 || exp_total <= 0) {
        throw std::runtime_error(std::format(
            "Inkling: {:.1f} GiB of VRAM free, not enough for the dense weights, the state and {} positions of context",
            b.free_vram / 1073741824.0, floor_ctx));
    }

    // Above the floor the KV takes at most 25 % of the post-base VRAM so that experts keep the rest (an unmeasured
    // split: the speed cost of an expert slot against a context step has not been measured on the cards it matters
    // for).
    int64_t ctx = std::min(b.wanted_ctx, fit_max);
    if (b.bytes_per_pos > 0 && ctx > floor_ctx) {
        const int64_t cap_row = b.cap_bytes_per_pos > 0 ? b.cap_bytes_per_pos : b.bytes_per_pos;
        const int64_t kv_cap = std::max<int64_t>(floor_ctx, (avail_offload / 4) / cap_row);
        ctx = std::min(ctx, kv_cap);
    }
    if (b.auto_ctx) ctx = std::max(floor_ctx, std::min(plan_default_context(b), fit_max));
    const int64_t kv_bytes = ctx * b.bytes_per_pos;
    const int64_t exp_avail = std::max<int64_t>(0, avail_offload - kv_bytes);
    const std::vector<int64_t> per_exp = resolve_per_expert_bytes(b, L);

    VramPlan p;
    p.max_ctx = ctx;
    p.vram_experts = allocate_core_first_bytes(L, b.n_expert, b.loop_start, b.loop_end, per_exp, exp_avail);
    p.n_expert = b.n_expert;
    int64_t total_vram_slots = 0;
    int64_t vram_bytes = 0;
    for (int il = 0; il < L; il++) {
        total_vram_slots += p.vram_experts[(size_t)il];
        vram_bytes += (int64_t)p.vram_experts[(size_t)il] * per_exp[(size_t)il];
    }
    p.vram_experts_per_layer = (int)(total_vram_slots / L);
    p.vram_expert_bytes = (size_t)std::min(vram_bytes, exp_total);
    p.host_expert_bytes = (size_t)std::max<int64_t>(0, exp_total - (int64_t)p.vram_expert_bytes);
    return p;
}

}  // namespace detail

// Chooses between keeping every routed expert in VRAM and offloading some to host RAM. The goal is the largest
// context the setup asked for, never less than the all-in-VRAM layout would give:
// - all experts fit together with wanted_ctx: no offload;
// - they fit only with a smaller context (down to the 2048-position floor): also plan the offload, and take it when
//   its context is larger (core layers stay in VRAM, so the speed cost is small; a context of a few thousand tokens
//   cannot hold one coding-agent prompt);
// - the offload cannot be planned (host RAM too small): keep the all-in-VRAM layout with its smaller context.
inline VramPlan plan_vram(const VramBudget& b) {
    const int L = std::max(1, b.n_layer);
    const int64_t exp_total = expert_total_bytes(b);
    const int64_t min_ctx = std::min<int64_t>(b.wanted_ctx, 256);
    const int64_t usable = b.free_vram - b.reserve - b.runtime_bytes;
    const int64_t base_no_exp = b.non_expert_weights + b.fixed_buffers + b.drafter_bytes;
    const int64_t avail_full = usable - base_no_exp - exp_total;
    const int64_t fit_full = b.bytes_per_pos > 0 ? avail_full / b.bytes_per_pos : b.wanted_ctx;
    const int64_t full_min = std::min<int64_t>(b.wanted_ctx, 2048);

    const bool full_viable = fit_full >= std::max<int64_t>(min_ctx, full_min);
    if (full_viable && fit_full >= b.wanted_ctx) return detail::plan_all_in_vram(b, L, exp_total, fit_full);
    if (!full_viable) {
        VramPlan off = detail::plan_offload(b, L, exp_total, usable, base_no_exp, min_ctx);
        check_host_ram(off.host_expert_bytes, b.free_host_ram);
        return off;
    }
    // Here the offload has more VRAM for KV than the all-in-VRAM layout, so its context floor holds
    if (b.n_expert > 0 && exp_total > 0) {
        const VramPlan off = detail::plan_offload(b, L, exp_total, usable, base_no_exp, min_ctx);
        if (off.max_ctx > fit_full && host_ram_fits(off.host_expert_bytes, b.free_host_ram)) return off;
    }
    return detail::plan_all_in_vram(b, L, exp_total, fit_full);
}

}  // namespace tona::inkling
