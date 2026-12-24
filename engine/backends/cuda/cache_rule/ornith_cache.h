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
    c.limits = in.limits, c.options = in.options, c.price = step_price(in.step, in.curve);
    c.plan = [&in](const OffloadLimits& lim, const KvPlanOptions& opt) {
        const OffloadPlan p = plan_offload_vram_split(*in.weights, *in.hp, *in.layout, lim, opt);
        const bool dropped = lim.enable_mtp && in.weights->mtp > 0 && in.hp->n_mtp > 0 && !p.mtp_enabled;
        return CachePlanView{p.dense_fits, p.max_ctx, p.slots_per_layer, p.kv_hot, dropped};
    };
    c.slot_step_bytes = in.weights->expert_bytes * in.hp->n_layer;
    return c;
}

inline backend::CachePlacement ornith_choose(const OrnithCacheInput& in) { return choose_placement(ornith_choice(in)); }

inline backend::CachePlacement ornith_place(const OrnithCacheInput& in) { return place_placement(ornith_choice(in)); }

inline bool ornith_apply(const OrnithCacheInput& in, bool ctx_auto, OffloadLimits& lim, KvPlanOptions& opt) {
    return apply_cache_choice(ornith_choice(in), ctx_auto, lim, opt);
}

}  // namespace tona::cuda
