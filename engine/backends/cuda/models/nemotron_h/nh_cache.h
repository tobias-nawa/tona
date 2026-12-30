// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The cache rule (backends/cuda/cache_rule/cache_choice.h) for Bolt (nemotron_h): its planner with the KV split as the
// model of the slots, the price of a step from the weights of the file and the miss curve of its router
// (models/nemotron_h/miss_curve_data.h). The slots of a layer differ by layer; the plan reports the smallest.
// Host-only, tested without a card.
#pragma once

#include <vector>

#include "backends/cuda/cache_rule/cache_choice.h"
#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "core/memory/moe_price.h"

namespace tona::cuda {

struct NhCacheInput {
    const WeightPlan* weights = nullptr;
    const NemotronHparams* hp = nullptr;
    const std::vector<NemotronLayer>* layers = nullptr;
    const NhSeqLayout* layout = nullptr;
    KvShape shape;  // as the backend builds it for plan_kv_split
    OffloadLimits limits;
    KvPlanOptions options;
    StepShape step;
    MissCurve curve;
};

inline CacheChoiceInput nh_choice(const NhCacheInput& in) {
    CacheChoiceInput c;
    c.limits = rule_limits(in.limits), c.price = step_price(in.step, in.curve);
    c.plan = rule_plan(in.limits, in.options, [&in](const OffloadLimits& lim, const KvPlanOptions& opt) {
        const NhOffloadPlan p = plan_kv_split<NhOffloadPlan>(in.shape, lim, opt, [&](const OffloadLimits& h) {
            return plan_nh_offload_vram(*in.weights, *in.hp, *in.layers, *in.layout, h);
        });
        return CachePlanView{p.base.dense_fits, p.base.max_ctx, p.base.slots_per_layer, p.base.kv_hot};
    });
    c.slot_step_bytes = in.weights->expert_bytes * in.hp->n_layer;
    return c;
}

inline bool nh_apply(const NhCacheInput& in, bool ctx_auto, OffloadLimits& lim, KvPlanOptions& opt) {
    return apply_cache_choice(nh_choice(in), ctx_auto, lim, opt);
}

// The same with pages that move: use the sum of per-MoE-layer expert bytes so paged_model matches nh_plan.h
inline bool nh_apply_grow(const NhCacheInput& in, bool ctx_auto, const backend::PageShape& pages, OffloadLimits& lim,
                          KvPlanOptions& opt) {
    CacheChoiceInput c = nh_choice(in);
    size_t sum_exp = 0;
    int max_used = 1;
    for (const NemotronLayer& l : *in.layers) {
        if (l.kind != BoltBlockKind::Moe || l.n_expert == 0) continue;
        sum_exp += nh_align256(l.moe.up_exps->bytes / l.n_expert) + nh_align256(l.moe.down_exps->bytes / l.n_expert);
        max_used = std::max<int>(max_used, static_cast<int>(l.n_used));
    }
    if (sum_exp > 0) c.slot_step_bytes = sum_exp;
    return apply_grow_choice(c, ctx_auto, pages, max_used, lim, opt);
}

}  // namespace tona::cuda
