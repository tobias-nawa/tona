// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where the KV cells of an expert-offload model lie on a card and how many positions that allows (core/memory/
// cache_rule.h), with the engine's own planner of the model as the model of the slots. The same function serves every
// model whose slots are an LRU cache of experts (Ornith, Coder, Bolt): the model supplies its planner as `plan` and its
// price of a step (ornith_price.h step_price with the miss curve of its router). The engine calls it at every start;
// the setup calls it with the shape of the file and the card it was told about, so the number it shows is the one the
// engine would pick. Host-only (no CUDA headers), unit-tested without a card.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <utility>

#include "backends/cuda/ctx_fit.h"
#include "backends/cuda/kv_plan.h"
#include "core/memory/cache_rule.h"
#include "models/context_floors.h"

namespace tona::cuda {

// What the rule needs of a plan: the planner's own fields, whatever the model's plan type is
struct CachePlanView {
    bool dense_fits = false;
    int64_t max_ctx = 0;
    int slots_per_layer = 0;
    int64_t kv_hot = 0;
    bool head_dropped = false;  // the head was asked for (enable_mtp, head bytes) and the plan left it out
};

struct CacheChoiceInput {
    OffloadLimits limits;   // the card and the host as the planner sees them; max_ctx is the request
    KvPlanOptions options;  // the format; hot_cells is the rule's own output
    backend::StepPrice price;
    std::function<CachePlanView(const OffloadLimits&, const KvPlanOptions&)>
        plan;  // the model's planner, with the split
    // The reserve as the engine takes it at a given free memory (it is adaptive, plan.h cuda_startup_reserve); empty:
    // limits.reserve_vram at any free memory
    std::function<size_t(size_t free_vram)> reserve_at;
    size_t slot_step_bytes = 0;  // the bytes of one expert slot in every layer: the unit by which the placement changes
};

namespace detail {

inline backend::CacheModel cache_model(const CacheChoiceInput& in) {
    const auto plan_at = [&in](int64_t ctx, int64_t hot, bool policy) {
        OffloadLimits lim = in.limits;
        lim.max_ctx = ctx;
        KvPlanOptions opt = in.options;
        opt.mode = policy ? KvSplitMode::kAlways : KvSplitMode::kAuto;
        opt.hot_cells = policy ? -1 : hot;
        return in.plan(lim, opt);
    };
    backend::SlotsFn slots = [plan_at](int64_t ctx, int64_t hot) {
        const CachePlanView p = plan_at(ctx, hot, false);
        return p.dense_fits && !p.head_dropped && p.max_ctx >= ctx ? p.slots_per_layer : 0;
    };
    backend::HotFn hot_of = [plan_at](int64_t ctx) {
        const CachePlanView p = plan_at(ctx, 0, true);
        return p.dense_fits && !p.head_dropped ? std::min(p.kv_hot, p.max_ctx) : int64_t{0};
    };
    return {in.price, std::move(slots), std::move(hot_of)};
}

inline backend::CacheRule cache_rule() { return {kSmallestOfferedCtx, kContextLossShare, kFitCtxGrain}; }

}  // namespace detail

// The context the request lowers to and the cells that stay in VRAM, for a context left on auto. The loss is measured
// on the card at hand with its own plan: a short chat at the base context with the cache whole is the base, so a card
// with more slots at the base is stricter and the result is not monotone in the memory. A plan that drops a requested
// head is no plan.
inline backend::CachePlacement choose_placement(const CacheChoiceInput& in) {
    return backend::choose_cache(detail::cache_rule(), detail::cache_model(in), in.limits.max_ctx);
}

// What the rule gives at the lowest, over the free memory between in.limits.free_vram and `free_hi` (a setup knows the
// free memory only within a range). The rule is not monotone: the context rises with the memory until the slots of a
// chat at the base context grow by one, which makes the limit stricter and lowers it. The lowest values therefore lie
// at both ends and just after each of these steps; they are found by walking the memory in the bytes of one expert
// slot of all layers (the unit by which the slots change) and halving down to the byte where the base slots change.
inline backend::CachePlacement lowest_placement(const CacheChoiceInput& in, size_t free_hi) {
    const size_t unit = std::max<size_t>(1, in.slot_step_bytes);
    const int64_t base = std::min(detail::cache_rule().base_ctx, in.limits.max_ctx);
    const auto with_free = [&](size_t free_vram) {
        CacheChoiceInput at = in;
        at.limits.free_vram = free_vram;
        if (in.reserve_at) at.limits.reserve_vram = in.reserve_at(free_vram);
        return at;
    };
    const auto base_slots = [&](size_t free_vram) {
        return detail::cache_model(with_free(free_vram)).slots(base, base);
    };
    const auto at_free = [&](size_t free_vram) { return choose_placement(with_free(free_vram)); };
    const size_t lo = in.limits.free_vram, hi = std::max(lo, free_hi);
    backend::CachePlacement low = at_free(lo);
    const auto take = [&](size_t f) {
        const backend::CachePlacement c = at_free(f);
        if (c.ctx < low.ctx) low = c;
    };
    take(hi);
    int prev_slots = base_slots(lo);
    size_t prev = lo;
    for (size_t f = lo; f < hi;) {
        f = std::min(hi, f + unit);
        const int n = base_slots(f);
        if (n != prev_slots) {
            size_t a = prev, b = f;  // the base slots change in (a, b]
            while (b - a > 1) {
                const size_t mid = a + (b - a) / 2;
                (base_slots(mid) == prev_slots ? a : b) = mid;
            }
            take(b);
            prev_slots = n;
        }
        prev = f;
    }
    return low;
}

// The placement of a context that was asked for by number
inline backend::CachePlacement place_placement(const CacheChoiceInput& in) {
    return backend::place_cache(detail::cache_rule(), detail::cache_model(in), in.limits.max_ctx);
}

// At a start: where the cells lie and, with the context on auto, how far it goes. The context asked for by number stays
// as it is. A setting that names the placement (TONA_KV_SPLIT, TONA_KV_VRAM_GB) wins and the rule stays out. The answer
// goes into `lim` and `opt`. Returns false when the rule did not decide (setting, or the start does not fit either way:
// the planner then says why).
inline bool apply_cache_choice(const CacheChoiceInput& in, bool ctx_auto, OffloadLimits& lim, KvPlanOptions& opt) {
    if (opt.mode != KvSplitMode::kAuto || opt.vram_gb >= 0.0) return false;
    const backend::CachePlacement c = ctx_auto ? choose_placement(in) : place_placement(in);
    if (c.slots <= 0) return false;
    if (ctx_auto) lim.max_ctx = c.ctx;
    opt.hot_cells = c.hot;
    return true;
}

// The line a start logs when the rule decided
inline void log_cache_choice(int64_t asked, const OffloadLimits& lim, const KvPlanOptions& opt) {
    std::fprintf(stderr, "cache rule: context %lld of %lld asked, %lld cells of every layer in VRAM\n",
                 static_cast<long long>(lim.max_ctx), static_cast<long long>(asked),
                 static_cast<long long>(std::min(opt.hot_cells, lim.max_ctx)));
}

}  // namespace tona::cuda
