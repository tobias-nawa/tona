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

#include "backends/cuda/cache_rule/cache_choice.h"
#include "backends/cuda/cache_rule/ornith_price.h"
#include "backends/cuda/ctx_fit.h"
#include "backends/cuda/kv_plan.h"
#include "core/memory/cache_rule.h"
#include "models/context_floors.h"
#include "models/inkling/vram_plan.h"
#include "models/qwen35moe/drafter_gain_data.h"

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

// The Ornith planner (plan_offload_vram_split) as the model of the slots
inline CacheChoiceInput ornith_choice(const OrnithCacheInput& in) {
    CacheChoiceInput c;
    c.limits = rule_limits(in.limits), c.price = step_price(in.step, in.curve);
    c.agents_vary = true;
    c.plan = rule_plan(in.limits, in.options, [&in](const OffloadLimits& lim, const KvPlanOptions& opt) {
        const OffloadPlan p = plan_offload_vram_split(*in.weights, *in.hp, *in.layout, lim, opt);
        const bool dropped = lim.enable_mtp && in.weights->mtp > 0 && in.hp->n_mtp > 0 && !p.mtp_enabled;
        return CachePlanView{p.dense_fits, p.max_ctx, p.slots_per_layer, p.kv_hot, dropped};
    });
    c.slot_step_bytes = in.weights->expert_bytes * in.hp->n_layer;
    return c;
}

inline backend::CachePlacement ornith_choose(const OrnithCacheInput& in) { return choose_placement(ornith_choice(in)); }

inline backend::CachePlacement ornith_place(const OrnithCacheInput& in) { return place_placement(ornith_choice(in)); }

// True where the start has the MTP head as a variant of the rule
inline bool ornith_has_head(const OrnithCacheInput& in) {
    return in.limits.enable_mtp && in.weights->mtp > 0 && in.hp->n_mtp > 0;
}

// The rule's input with the head as one more variant (cache_choice.h): the drafter's price, the plain one beside it.
// The engine's start and the setup both take it from here.
inline CacheChoiceInput ornith_head_choice(const OrnithCacheInput& in) {
    CacheChoiceInput c = ornith_choice(in);
    c.price_without_head = c.price;
    c.price = backend::drafter_price(c.price, static_cast<int>(in.hp->n_expert), kQwen35MoeDrafterGain);
    return c;
}

inline bool ornith_apply(const OrnithCacheInput& in, bool ctx_auto, OffloadLimits& lim, KvPlanOptions& opt) {
    if (!ornith_has_head(in)) return apply_cache_choice(ornith_choice(in), ctx_auto, lim, opt);
    return apply_head_choice(ornith_head_choice(in), ctx_auto, lim, opt);
}

// The same with pages that move: the context and the head from the walk of grow_plan.h
inline bool ornith_apply_grow(const OrnithCacheInput& in, bool ctx_auto, const backend::PageShape& pages,
                              OffloadLimits& lim, KvPlanOptions& opt) {
    const CacheChoiceInput on = ornith_has_head(in) ? ornith_head_choice(in) : ornith_choice(in);
    return apply_grow_choice(on, ctx_auto, pages, static_cast<int>(in.hp->n_expert_used), lim, opt);
}

}  // namespace tona::cuda
