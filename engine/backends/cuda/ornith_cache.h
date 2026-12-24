// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where the KV cells of the Ornith family lie on a card and how many positions that allows (core/memory/cache_rule.h),
// with the engine's own planner as the model of the slots. The engine calls it at every start; the setup calls it with
// the shape of the file and the card it was told about, so the number it shows is the one the engine would pick.
// Host-only (no CUDA headers), unit-tested without a card.
#pragma once

#include <algorithm>
#include <utility>
#include <vector>

#include "backends/cuda/ctx_fit.h"
#include "backends/cuda/kv_plan.h"
#include "backends/cuda/ornith_price.h"
#include "core/memory/cache_rule.h"
#include "models/context_floors.h"
#include "models/inkling/vram_plan.h"

namespace tona::cuda {

struct OrnithCacheInput {
    const WeightPlan* weights = nullptr;
    const Qwen35Hparams* hp = nullptr;
    const SeqLayout* layout = nullptr;
    OffloadLimits limits;   // the card and the host as the planner sees them; max_ctx is the request
    KvPlanOptions options;  // the format; hot_cells is the rule's own output
    StepShape step;         // the rates and the bytes a step reads
    MissCurve curve;
};

namespace detail {

inline backend::CacheModel ornith_model(const OrnithCacheInput& in) {
    const auto plan_at = [&in](int64_t ctx, int64_t hot, bool policy) {
        OffloadLimits lim = in.limits;
        lim.max_ctx = ctx;
        KvPlanOptions opt = in.options;
        opt.mode = policy ? KvSplitMode::kAlways : KvSplitMode::kAuto;
        opt.hot_cells = policy ? -1 : hot;
        return plan_offload_vram_split(*in.weights, *in.hp, *in.layout, lim, opt);
    };
    backend::SlotsFn slots = [plan_at](int64_t ctx, int64_t hot) {
        const OffloadPlan p = plan_at(ctx, hot, false);
        return p.dense_fits && p.max_ctx >= ctx ? p.slots_per_layer : 0;
    };
    backend::HotFn hot_of = [plan_at](int64_t ctx) {
        const OffloadPlan p = plan_at(ctx, 0, true);
        return p.dense_fits ? std::min(p.kv_hot, p.max_ctx) : int64_t{0};
    };
    return {step_price(in.step, in.curve), std::move(slots), std::move(hot_of)};
}

inline backend::CacheRule ornith_rule() { return {kSmallestOfferedCtx, kContextLossShare, kFitCtxGrain}; }

}  // namespace detail

// The context the request lowers to and the cells that stay in VRAM, for a context left on auto. A larger card never
// gets less than a smaller one: the loss is measured against the base context of the card at hand, and a card with more
// slots at the base is stricter, so the plans of the smaller cards (in steps of an eighth of an expert slot of all
// layers, the unit by which the placement changes) are tried too and the largest context wins. Their placements fit the
// larger card, which only has more slots left.
inline backend::CachePlacement ornith_choose(const OrnithCacheInput& in) {
    constexpr int kStepsPerSlot = 8;
    const size_t step =
        std::max<size_t>(1, in.weights->expert_bytes * in.hp->n_layer / kStepsPerSlot);  // one slot of every layer
    backend::CachePlacement best =
        backend::choose_cache(detail::ornith_rule(), detail::ornith_model(in), in.limits.max_ctx);
    OrnithCacheInput smaller = in;
    while (smaller.limits.free_vram > smaller.limits.reserve_vram + step) {
        smaller.limits.free_vram -= step;
        const backend::CachePlacement c =
            backend::choose_cache(detail::ornith_rule(), detail::ornith_model(smaller), in.limits.max_ctx);
        if (c.slots <= 0) break;
        if (c.ctx > best.ctx) best = c;
    }
    return best;
}

// The placement of a context that was asked for by number
inline backend::CachePlacement ornith_place(const OrnithCacheInput& in) {
    return backend::place_cache(detail::ornith_rule(), detail::ornith_model(in), in.limits.max_ctx);
}

// At a start: where the cells lie and, with the context on auto, how far it goes. The context asked for by number stays
// as it is. A setting that names the placement (TONA_KV_SPLIT, TONA_KV_VRAM_GB) wins and the rule stays out. `in` holds
// the card, the format and the rates as the engine measured them; the answer goes into `lim` and `opt`. Returns false
// when the rule did not decide (setting, or the start does not fit either way: the planner then says why).
inline bool ornith_apply(const OrnithCacheInput& in, bool ctx_auto, OffloadLimits& lim, KvPlanOptions& opt) {
    if (opt.mode != KvSplitMode::kAuto || opt.vram_gb >= 0.0) return false;
    const backend::CachePlacement c = ctx_auto ? ornith_choose(in) : ornith_place(in);
    if (c.slots <= 0) return false;
    if (ctx_auto) lim.max_ctx = c.ctx;
    opt.hot_cells = c.hot;
    return true;
}

}  // namespace tona::cuda
