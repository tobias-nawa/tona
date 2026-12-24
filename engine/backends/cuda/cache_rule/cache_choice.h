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
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "backends/cuda/ctx_fit.h"
#include "backends/cuda/kv_plan.h"
#include "core/memory/cache_rule.h"
#include "core/memory/drafter_choice.h"
#include "core/memory/kv_rows.h"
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
    // The price of the same start without its head (plain decode): `price` is the one with the head where there is one
    std::optional<backend::StepPrice> price_without_head;
    std::function<CachePlanView(const OffloadLimits&, const KvPlanOptions&)>
        plan;                    // the model's planner, with the split
    size_t slot_step_bytes = 0;  // the bytes of one expert slot in every layer: the unit by which the placement changes
    // True where the agents enter the plan through `limits.seqs` alone: the rule may then take a start made for more
    bool agents_vary = false;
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

inline backend::CacheRule cache_rule() {
    return {kSmallestOfferedCtx, kContextLossShare, kFitCtxGrain, kAgentPromptTokens};
}

}  // namespace detail

// The price per token the loss is measured against: the fastest admissible start at the base context, whole or split
// (core/memory/cache_rule.h base_price), 0 where that start does not fit and the rule stays undecided
inline double base_ms_of(const CacheChoiceInput& in) {
    return backend::detail::base_price(detail::cache_rule(), detail::cache_model(in), in.limits.max_ctx);
}

// The drafter as one more dimension of the rule (core/memory/drafter_choice.h): the same start with the head (its price
// in ms per token) and without it (the plain price, enable_mtp off in the plan). The base the loss is measured against
// is the faster of both at the base context. Each variant gets its own best context; at equal context the head stays
// unless plain decode is more than the keep margin faster; a start with more context wins.
struct HeadChoice {
    backend::CachePlacement placement;
    bool head = true;
    double on_ms = 0.0, off_ms = 0.0;  // ms per token of the placement of each variant at the base context
    size_t free_vram = 0;              // the free memory the choice was made at: the card's, or a smaller one's (below)
    int seqs = 1;                      // the agents it was made for: the start's, or more (below)
};

inline CacheChoiceInput without_head(const CacheChoiceInput& plain) {
    CacheChoiceInput off = plain;
    off.limits.enable_mtp = false;
    if (plain.price_without_head) off.price = *plain.price_without_head;
    return off;
}

// `on` carries the price with the drafter, `off` the plain one and the plan without the head
inline HeadChoice choose_with_head(const CacheChoiceInput& on, const CacheChoiceInput& off, bool by_number) {
    const backend::CacheRule rule = detail::cache_rule();
    const backend::CacheModel m_on = detail::cache_model(on), m_off = detail::cache_model(off);
    const double ms_on = backend::detail::base_price(rule, m_on, on.limits.max_ctx);
    const double ms_off = backend::detail::base_price(rule, m_off, on.limits.max_ctx);
    double base_ms = std::max(ms_on, ms_off);  // the faster start at the base context; 0: neither fits
    if (ms_on > 0.0 && ms_off > 0.0) base_ms = std::min(ms_on, ms_off);
    const auto pick = [&](const backend::CacheModel& m) {
        return by_number ? backend::place_cache(rule, m, on.limits.max_ctx, base_ms)
                         : backend::choose_cache(rule, m, on.limits.max_ctx, base_ms);
    };
    const backend::CachePlacement c_on = ms_on > 0.0 ? pick(m_on) : backend::CachePlacement{};
    const backend::CachePlacement c_off = ms_off > 0.0 ? pick(m_off) : backend::CachePlacement{};
    HeadChoice r{c_on, true, c_on.short_ms, c_off.short_ms};
    if (c_on.slots <= 0) {
        r.placement = c_off, r.head = false;
    } else if (c_off.slots > 0) {
        // Each start has its own best context, and context comes before speed: a start that reaches more of it wins,
        // so a larger card never gives less. At equal context the head stays unless plain decode is faster by the
        // margin.
        const bool off_wins =
            c_off.ctx > c_on.ctx || (c_off.ctx == c_on.ctx && !backend::drafter_keeps(c_on.short_ms, c_off.short_ms));
        if (off_wins) r.placement = c_off, r.head = false;
    }
    return r;
}

namespace detail {

// The rule at the free memory of `in` and nothing else: the largest context that keeps the loss share against the base
// of this very card. Not monotone in the memory: one more slot at the base context makes the base faster and the limit
// stricter, so the context can fall where the card grows.
inline backend::CachePlacement choose_here(const CacheChoiceInput& in) {
    return backend::choose_cache(cache_rule(), cache_model(in), in.limits.max_ctx);
}

// The fine lattice (a fraction of a slot) within one step of each of the best points of the coarse walk
struct Lattice {
    int seqs = 1;
    size_t top = 0, unit = 0, slot = 0;  // the highest point, the coarse step, one expert slot of all layers
};

template <class With, class Choose>
void refine_around_best(std::vector<HeadChoice> points, const Lattice& lat, const With& with, HeadChoice& best,
                        Choose choose) {
    const auto& [seqs, top, unit, slot] = lat;
    constexpr size_t kRefine = 4, kRefined = 16;
    const auto by_ctx = [](const HeadChoice& a, const HeadChoice& b) { return a.placement.ctx > b.placement.ctx; };
    const size_t n = std::min(kRefined, points.size());
    std::partial_sort(points.begin(), points.begin() + n, points.end(), by_ctx);
    const size_t fine = std::max<size_t>(1, slot / kRefine);
    std::set<size_t> seen;  // the windows of neighboring points overlap
    for (size_t i = 0; i < n; i++) {
        const size_t mid = points[i].free_vram;
        for (size_t f = mid > unit ? mid - unit + fine : fine; f < mid + unit && f <= top; f += fine) {
            if (!seen.insert(f).second) continue;
            const HeadChoice c = choose(with(f));
            if (c.placement.slots > 0 && c.placement.ctx > best.placement.ctx)
                best = c, best.free_vram = f, best.seqs = seqs;
        }
    }
}

// The best choice for exactly `seqs` agents at the free memory of `in` and below: a coarse walk over a lattice of
// a few expert slots, then the fine lattice around the best points (the context also moves by a few percent inside
// one slot). The lattice is anchored at multiples of the unit, not at the card's own free memory: a larger card then
// walks every point a smaller one walks. The walk ends where no start fits, or at once where the asked context is
// reached. `any` is false when no point fits.
template <class Choose>
HeadChoice walk_for_agents(const CacheChoiceInput& in, int seqs, Choose choose, bool& any) {
    constexpr size_t kSlotsPerStep = 2;
    const size_t slot = std::max<size_t>(1, in.slot_step_bytes);  // a slot of all layers: the unit the slots change by
    const size_t unit = slot * kSlotsPerStep;
    const auto with = [&](size_t free_vram) {
        CacheChoiceInput at = in;
        at.limits.free_vram = free_vram, at.limits.seqs = seqs;
        return at;
    };
    const size_t top = in.limits.free_vram / unit * unit;
    HeadChoice best;
    std::vector<HeadChoice> points;  // every point of the coarse walk that fits
    any = false;
    for (size_t f = top; f > 0 && (!any || best.placement.ctx < in.limits.max_ctx); f -= std::min(f, unit)) {
        const HeadChoice c = choose(with(f));
        if (c.placement.slots <= 0) {
            if (f != top) break;  // a start that does not fit here does not fit with less
            continue;
        }
        points.push_back(c), points.back().free_vram = f, points.back().seqs = seqs;
        if (!any || c.placement.ctx > best.placement.ctx) best = points.back(), any = true;
    }
    if (!any) return best;
    refine_around_best(std::move(points), {seqs, top, unit, slot}, with, best, choose);
    return best;
}

// A larger card never gives less context, and fewer agents never get less: either can leave memory unused and run what
// a smaller card or more agents run. The best of the choices at the free memory of `in` and below (walk_for_agents),
// for the agents of `in` and, where only `limits.seqs` sets them, up to the most the engine serves, each walked alone
// and the larger context kept. `choose` gives a HeadChoice at a free memory (with the reserve the engine takes there).
template <class Choose>
HeadChoice best_at_or_below(const CacheChoiceInput& in, Choose choose) {
    const int most = in.agents_vary ? std::max(in.limits.seqs, kvrows::kMaxAgentsAll) : in.limits.seqs;
    HeadChoice best;
    bool found = false;
    for (int n = in.limits.seqs; n <= most; n++) {
        bool any = false;
        const HeadChoice c = walk_for_agents(in, n, choose, any);
        if (any && (!found || c.placement.ctx > best.placement.ctx)) best = c, found = true;
    }
    if (!found) {  // nothing fits on the lattice: the card's own start decides
        best = choose(in);
        best.free_vram = in.limits.free_vram, best.seqs = in.limits.seqs;
    }
    return best;
}

// The cells that stay in VRAM for the context `found` (made on a smaller card or for more agents) on the card and for
// the agents of `in`: the placement of that context by number (cache_rule.h place_cache), so the limits of the card
// itself hold. The card has the memory the context was made for and more, so the context stays; no start there:
// `found` as it is.
inline backend::CachePlacement settle_here(const CacheChoiceInput& in, const backend::CachePlacement& found) {
    CacheChoiceInput at = in;
    at.limits.max_ctx = found.ctx;
    const backend::CachePlacement p = backend::place_cache(cache_rule(), cache_model(at), found.ctx);
    return p.slots > 0 && p.ctx == found.ctx ? p : found;
}

}  // namespace detail

// The context the request lowers to and the cells that stay in VRAM, for a context left on auto. The loss is measured
// on a card with its own plan: a short chat at the base context with the cache whole is the base. A plan that drops a
// requested head is no plan. A larger card never gives less context (detail::best_at_or_below), so the placement may
// come from a smaller card: `made_at_free` is the free memory it was made at, where its loss limit holds.
inline backend::CachePlacement choose_placement(const CacheChoiceInput& in, size_t* made_at_free = nullptr,
                                                int* made_for_seqs = nullptr) {
    const HeadChoice c = detail::best_at_or_below(
        in, [](const CacheChoiceInput& at) { return HeadChoice{detail::choose_here(at), true, 0.0, 0.0, 0}; });
    if (made_at_free != nullptr) *made_at_free = c.free_vram;
    if (made_for_seqs != nullptr) *made_for_seqs = c.seqs;
    if (c.free_vram == in.limits.free_vram && c.seqs == in.limits.seqs) return c.placement;
    return detail::settle_here(in, c.placement);
}

// The head as a variant, with the same guarantee: the best choice at this free memory and below
inline HeadChoice choose_head_placement(const CacheChoiceInput& on) {
    HeadChoice c = detail::best_at_or_below(
        on, [](const CacheChoiceInput& at) { return choose_with_head(at, without_head(at), false); });
    if (c.free_vram != on.limits.free_vram || c.seqs != on.limits.seqs)
        c.placement = detail::settle_here(c.head ? on : without_head(on), c.placement);
    return c;
}

// What the rule gives at the lowest, over the free memory from in.limits.free_vram up (a setup knows the free memory
// only within a range). The rule never gives less on a larger card, so the lowest is the choice at the low end.
inline backend::CachePlacement lowest_placement(const CacheChoiceInput& in, size_t) { return choose_placement(in); }

// The same with the head as a variant; `at_lowest` receives the choice
inline backend::CachePlacement lowest_head_placement(const CacheChoiceInput& on, size_t,
                                                     HeadChoice* at_lowest = nullptr) {
    const HeadChoice low = choose_head_placement(on);
    if (at_lowest != nullptr) *at_lowest = low;
    return low.placement;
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

// The line a start logs when the rule decided
inline void log_cache_choice(int64_t asked, const OffloadLimits& lim, const KvPlanOptions& opt) {
    std::fprintf(stderr, "cache rule: context %lld of %lld asked, %lld cells of every layer in VRAM\n",
                 static_cast<long long>(lim.max_ctx), static_cast<long long>(asked),
                 static_cast<long long>(std::min(opt.hot_cells, lim.max_ctx)));
}

}  // namespace tona::cuda
