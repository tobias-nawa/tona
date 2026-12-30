// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The cache rule of core/memory/cache_choice.h on the CUDA planners: the model's OffloadLimits and KvPlanOptions stay
// here, and the rule gets them through the planner callback; the start's functions that read and write them
// (apply_cache_choice, apply_head_choice) are CUDA's. Host-only (no CUDA headers), unit-tested without a card.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "backends/cuda/ctx_fit.h"
#include "backends/cuda/kv_plan.h"
#include "core/memory/cache_choice.h"
#include "core/memory/grow_plan.h"
#include "core/memory/moe_price.h"

namespace tona::cuda {

using backend::base_ms_of;
using backend::CacheChoiceInput;
using backend::CachePlanView;
using backend::choose_head_placement;
using backend::choose_placement;
using backend::choose_with_head;
using backend::HeadChoice;
using backend::lowest_head_placement;
using backend::lowest_placement;
using backend::miss_rate;
using backend::moe_step_shape;
using backend::place_placement;
using backend::step_price;
using backend::StepShape;
using backend::without_head;

// The rule's planner callback for a CUDA planner: the limits and options of the model (`base`, `options`), with the
// five limits the rule sets and the split it asks for (`policy`: the backend's own, else `hot` cells in VRAM) put in.
// The two must stay alive as long as the callback.
template <class PlanFn>
backend::RulePlanFn rule_plan(const OffloadLimits& base, const KvPlanOptions& options, PlanFn plan) {
    return [&base, &options, plan = std::move(plan)](const backend::RuleLimits& r, int64_t hot, bool policy) {
        OffloadLimits lim = base;
        lim.max_ctx = r.max_ctx, lim.free_vram = r.free_vram, lim.reserve_vram = r.reserve_vram;
        lim.seqs = r.seqs, lim.enable_mtp = r.enable_mtp;
        KvPlanOptions opt = options;
        opt.mode = policy ? KvSplitMode::kAlways : KvSplitMode::kAuto;
        opt.hot_cells = policy ? -1 : hot;
        return plan(lim, opt);
    };
}

// The rule's limits of a model's OffloadLimits
inline backend::RuleLimits rule_limits(const OffloadLimits& lim) {
    return {lim.max_ctx, lim.free_vram, lim.reserve_vram, lim.seqs, lim.enable_mtp};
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

// The same with the head as a variant: the winner's placement goes into `lim` and `opt`, and `lim.enable_mtp` is turned
// off where the plain start won, so the plan and the runner do not load the head.
inline bool apply_head_choice(const CacheChoiceInput& on, bool ctx_auto, OffloadLimits& lim, KvPlanOptions& opt) {
    if (opt.mode != KvSplitMode::kAuto || opt.vram_gb >= 0.0) return false;
    const HeadChoice c = ctx_auto ? choose_head_placement(on) : choose_with_head(on, without_head(on), true);
    if (c.placement.slots <= 0) return false;
    if (ctx_auto) lim.max_ctx = c.placement.ctx;
    opt.hot_cells = c.placement.hot;
    lim.enable_mtp = c.head;
    if (c.on_ms > 0.0 && c.off_ms > 0.0) backend::log_drafter_choice(c.head, c.on_ms, c.off_ms);
    return true;
}

// With pages that move (core/memory/grow_plan.h): the context is the largest whose full cache still leaves the least
// slots, the slots at the start take what the first step of the cache does not use, and the head is a variant of the
// same walk. `pages` is the layout of the pool (granule, record, cache ranges); the setup calls the same function.
inline bool apply_grow_choice(const CacheChoiceInput& on, bool ctx_auto, const backend::PageShape& pages, int min_slots,
                              OffloadLimits& lim, KvPlanOptions& opt) {
    if (opt.mode != KvSplitMode::kAuto || opt.vram_gb >= 0.0) return false;
    backend::GrowRule rule;
    rule.first_step = lim.env.kv_step_init;
    rule.min_slots = min_slots;
    const bool has_head = on.price_without_head.has_value();
    const CacheChoiceInput off = without_head(on);  // the models hold references to their inputs
    const backend::CacheModel m_on = backend::paged_model(backend::detail::cache_model(on), pages, on.slot_step_bytes);
    const backend::CacheModel m_off =
        backend::paged_model(backend::detail::cache_model(off), pages, on.slot_step_bytes);
    const backend::GrowChoice g = has_head
                                      ? backend::grow_choose(m_on, m_off, rule, on.limits.max_ctx)
                                      : backend::GrowChoice{backend::grow_plan(m_on, rule, on.limits.max_ctx), false};
    if (g.plan.ctx <= 0) return false;
    if (!ctx_auto && g.plan.ctx < on.limits.max_ctx) return false;
    if (ctx_auto) lim.max_ctx = g.plan.ctx;
    opt.hot_cells = g.plan.hot_full;
    if (has_head) lim.enable_mtp = g.head;
    std::fprintf(stderr,
                 "cache rule (pages): %d slots per layer at the start (%.2f ms/tok), %d when full (%.2f ms/tok)\n",
                 g.plan.slots_first, g.plan.first_ms, g.plan.slots_full, g.plan.full_ms);
    return true;
}

// The line a start logs when the rule decided
inline void log_cache_choice(int64_t asked, const OffloadLimits& lim, const KvPlanOptions& opt) {
    std::fprintf(stderr, "cache rule: context %lld of %lld asked, %lld cells of every layer in VRAM\n",
                 static_cast<long long>(lim.max_ctx), static_cast<long long>(asked),
                 static_cast<long long>(std::min(opt.hot_cells, lim.max_ctx)));
}

}  // namespace tona::cuda
