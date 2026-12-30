// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The cache rule (backends/cuda/cache_rule/cache_choice.h) for the Qwen4 family (Coder and Qwen 4 on the qwen4exp
// backend): its planner with the KV split as the model of the slots, the price of a step from the weights of the file
// and the miss curve of its router (models/qwen4exp/miss_curve_data.h). Host-only, tested without a card.
#pragma once

#include "backends/cuda/cache_rule/cache_choice.h"
#include "backends/cuda/ctx_fit.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "core/memory/moe_price.h"
#include "models/qwen4exp/model_data.h"

namespace tona::cuda {

struct Q4CacheInput {
    const WeightPlan* weights = nullptr;
    const Hparams* hp = nullptr;
    const Q4SeqLayout* layout = nullptr;
    size_t mtp_weight_bytes = 0;
    KvShape shape;  // as the backend builds it for plan_kv_split
    OffloadLimits limits;
    KvPlanOptions options;
    StepShape step;
    MissCurve curve;
    const DrafterGain* gain = nullptr;  // the head's measured gain for this file; null: not measured
};

inline CacheChoiceInput q4_choice(const Q4CacheInput& in) {
    CacheChoiceInput c;
    // the sparse attention of the Coder reads the selected blocks only, from the cold part too (q4_plan.h max_cells)
    StepShape step = in.step;
    step.cold_cell_cap = static_cast<double>(in.hp->idx_top_k) + in.hp->idx_block;
    c.limits = rule_limits(in.limits), c.price = step_price(step, in.curve);
    c.price.cold_ms_per_cell *= kQwen4ExpColdReadFactor;
    c.agents_vary = true;
    c.plan = rule_plan(in.limits, in.options, [&in](const OffloadLimits& lim, const KvPlanOptions& opt) {
        const OffloadPlan p = plan_kv_split<OffloadPlan>(in.shape, lim, opt, [&](const OffloadLimits& h) {
            return plan_q4_offload_vram(*in.weights, *in.hp, *in.layout, h, in.mtp_weight_bytes);
        });
        const bool dropped = lim.enable_mtp && in.mtp_weight_bytes > 0 && !p.mtp_enabled;
        return CachePlanView{p.dense_fits, p.max_ctx, p.slots_per_layer, p.kv_hot, dropped};
    });
    c.slot_step_bytes = in.weights->expert_bytes * in.hp->n_layer;
    return c;
}

// True where the start has the MTP head as a variant of the rule: a head file and a measured gain for this model file
inline bool q4_has_head(const Q4CacheInput& in) {
    return in.limits.enable_mtp && in.mtp_weight_bytes > 0 && in.gain != nullptr;
}

// The rule's input with the head as one more variant (cache_choice.h): the drafter's price, the plain one beside it.
// The engine's start and the setup both take it from here.
inline CacheChoiceInput q4_head_choice(const Q4CacheInput& in) {
    CacheChoiceInput c = q4_choice(in);
    c.price_without_head = c.price;
    c.price = backend::drafter_price(c.price, static_cast<int>(in.hp->n_expert), *in.gain);
    return c;
}

// The start with its MTP head as one more variant of the rule (cache_choice.h apply_head_choice); without a head
// (switched off, no file, no measured gain for this model file) the plain rule: the head then runs where it fits, as it
// did before the rule had one, and no other model's gain is borrowed
inline bool q4_apply(const Q4CacheInput& in, bool ctx_auto, OffloadLimits& lim, KvPlanOptions& opt) {
    if (!q4_has_head(in)) return apply_cache_choice(q4_choice(in), ctx_auto, lim, opt);
    return apply_head_choice(q4_head_choice(in), ctx_auto, lim, opt);
}

// The same with pages that move: the context and the head from the walk of grow_plan.h
inline bool q4_apply_grow(const Q4CacheInput& in, bool ctx_auto, const backend::PageShape& pages, OffloadLimits& lim,
                          KvPlanOptions& opt) {
    const CacheChoiceInput on = q4_has_head(in) ? q4_head_choice(in) : q4_choice(in);
    return apply_grow_choice(on, ctx_auto, pages, static_cast<int>(in.hp->n_expert_used), lim, opt);
}

// The context the start ends with where the rule gives no placement: its planner lowers the asked context until the
// dense weights and the cache fit (ctx_fit.h), as in q4_backend.cu. The setup shows this number there.
inline int64_t q4_lowered_ctx(const Q4CacheInput& in) {
    OffloadLimits lim = in.limits;
    const auto plan_fn = [&](const OffloadLimits& l) {
        return plan_kv_split<OffloadPlan>(in.shape, l, in.options, [&](const OffloadLimits& h) {
            return plan_q4_offload_vram(*in.weights, *in.hp, *in.layout, h, in.mtp_weight_bytes);
        });
    };
    (void)plan_lowering_ctx(lim, plan_fn, [](const OffloadPlan& p) { return p.dense_fits; });
    return lim.max_ctx;
}

}  // namespace tona::cuda
