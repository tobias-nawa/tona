// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where the KV cells of an expert-offload model lie on a card and how many positions that allows (core/memory/
// cache_rule.h), with the planner of the model as the model of the slots. The same function serves every model whose
// slots are an LRU cache of experts (Ornith, Coder, Qwen 4, Bolt): the model supplies its planner as `plan` and its
// price of a step (moe_price.h step_price with the miss curve of its router). The engine calls it at every start; the
// setup calls it with the shape of the file and the card it was told about, so the number it shows is the one the
// engine would pick. Host-only and backend-free: the planners, the reserve function and the measured link rates of a
// backend stay in its own directory and are passed in.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "core/memory/cache_rule.h"
#include "core/memory/drafter_choice.h"
#include "core/memory/kv_rows.h"
#include "models/context_floors.h"

namespace tona::backend {

// What the rule changes of a plan: the planner's own limits are the model's, these five are the rule's to set
struct RuleLimits {
    int64_t max_ctx = 0;      // the request
    size_t free_vram = 0;     // the card's free memory the choice is made at
    size_t reserve_vram = 0;  // what the planner keeps back there
    int seqs = 1;             // the agents
    bool enable_mtp = true;   // the drafter's head is asked for
};

// What the rule needs of a plan: the planner's own fields, whatever the model's plan type is
struct CachePlanView {
    bool dense_fits = false;
    int64_t max_ctx = 0;
    int slots_per_layer = 0;
    int64_t kv_hot = 0;
    bool head_dropped = false;  // the head was asked for (enable_mtp, head bytes) and the plan left it out
};

// The planner of a model: its plan at the limits, with the cells that stay in VRAM (`hot`), or with the split the
// backend's own policy chooses (`policy`: `hot` is not used)
using RulePlanFn = std::function<CachePlanView(const RuleLimits&, int64_t hot, bool policy)>;

struct CacheChoiceInput {
    RuleLimits limits;  // the card and the request
    StepPrice price;
    // The price of the same start without its head (plain decode): `price` is the one with the head where there is one
    std::optional<StepPrice> price_without_head;
    RulePlanFn plan;             // the model's planner, with the split
    size_t slot_step_bytes = 0;  // the bytes of one expert slot in every layer: the unit by which the placement changes
    // True where the agents enter the plan through `limits.seqs` alone: the rule may then take a start made for more
    bool agents_vary = false;
};

namespace detail {

inline CacheModel cache_model(const CacheChoiceInput& in) {
    SlotsFn slots = [&in](int64_t ctx, int64_t hot) {
        RuleLimits lim = in.limits;
        lim.max_ctx = ctx;
        const CachePlanView p = in.plan(lim, hot, false);
        return p.dense_fits && !p.head_dropped && p.max_ctx >= ctx ? p.slots_per_layer : 0;
    };
    HotFn hot_of = [&in](int64_t ctx) {
        RuleLimits lim = in.limits;
        lim.max_ctx = ctx;
        const CachePlanView p = in.plan(lim, 0, true);
        return p.dense_fits && !p.head_dropped ? std::min(p.kv_hot, p.max_ctx) : int64_t{0};
    };
    return {in.price, std::move(slots), std::move(hot_of)};
}

inline CacheRule cache_rule() { return {kSmallestOfferedCtx, kContextLossShare, kCtxGrain, kAgentPromptTokens}; }

}  // namespace detail

// The price per token the loss is measured against: the fastest admissible start at the base context, whole or split
// (core/memory/cache_rule.h base_price), 0 where that start does not fit and the rule stays undecided
inline double base_ms_of(const CacheChoiceInput& in) {
    return detail::base_price(detail::cache_rule(), detail::cache_model(in), in.limits.max_ctx);
}

// The drafter as one more dimension of the rule (core/memory/drafter_choice.h): the same start with the head (its price
// in ms per token) and without it (the plain price, enable_mtp off in the plan). The base the loss is measured against
// is the faster of both at the base context. Each variant gets its own best context; at equal context the head stays
// unless plain decode is more than the keep margin faster; a start with more context wins.
struct HeadChoice {
    CachePlacement placement;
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

namespace detail {

// The base of the head as a variant: the faster start of both at the base context; 0: neither fits
inline double head_base_ms(const CacheModel& m_on, const CacheModel& m_off, int64_t max_ctx) {
    const double ms_on = base_price(cache_rule(), m_on, max_ctx), ms_off = base_price(cache_rule(), m_off, max_ctx);
    if (ms_on > 0.0 && ms_off > 0.0) return std::min(ms_on, ms_off);
    return std::max(ms_on, ms_off);
}

}  // namespace detail

// `on` carries the price with the drafter, `off` the plain one and the plan without the head
inline HeadChoice choose_with_head(const CacheChoiceInput& on, const CacheChoiceInput& off, bool by_number) {
    const CacheRule rule = detail::cache_rule();
    const CacheModel m_on = detail::cache_model(on), m_off = detail::cache_model(off);
    const double ms_on = detail::base_price(rule, m_on, on.limits.max_ctx);
    const double ms_off = detail::base_price(rule, m_off, on.limits.max_ctx);
    const double base_ms = detail::head_base_ms(m_on, m_off, on.limits.max_ctx);
    const auto pick = [&](const CacheModel& m) {
        return by_number ? place_cache(rule, m, on.limits.max_ctx, base_ms)
                         : choose_cache(rule, m, on.limits.max_ctx, base_ms);
    };
    const CachePlacement c_on = ms_on > 0.0 ? pick(m_on) : CachePlacement{};
    const CachePlacement c_off = ms_off > 0.0 ? pick(m_off) : CachePlacement{};
    HeadChoice r{c_on, true, c_on.short_ms, c_off.short_ms};
    if (c_on.slots <= 0) {
        r.placement = c_off, r.head = false;
    } else if (c_off.slots > 0) {
        // Each start has its own best context, and context comes before speed: a start that reaches more of it wins,
        // so a larger card never gives less. At equal context the head stays unless plain decode is faster by the
        // margin.
        const bool off_wins =
            c_off.ctx > c_on.ctx || (c_off.ctx == c_on.ctx && !drafter_keeps(c_on.short_ms, c_off.short_ms));
        if (off_wins) r.placement = c_off, r.head = false;
    }
    return r;
}

namespace detail {

// The rule at the free memory of `in` and nothing else: the largest context that keeps the loss share against the base
// of this very card. Not monotone in the memory: one more slot at the base context makes the base faster and the limit
// stricter, so the context can fall where the card grows.
inline CachePlacement choose_here(const CacheChoiceInput& in) {
    return choose_cache(cache_rule(), cache_model(in), in.limits.max_ctx);
}

// The most agents a start may be made for: where only `limits.seqs` sets them, the most the engine serves
inline int most_agents(const CacheChoiceInput& in) {
    return in.agents_vary ? std::max(in.limits.seqs, kvrows::kMaxAgentsAll) : in.limits.seqs;
}

// What a point of the walk can still give against the best context so far
enum class Reach { kNoFit, kNoMore, kMore };

// choose_cache's own test of one context: does a placement of it keep the loss limit against `base_ms`?
inline bool admits(const CacheRule& r, const CacheModel& m, double base_ms, int64_t ctx) {
    CachePlacement p;
    return best_placement(r, m, base_ms / (1.0 - r.loss_share), ctx, p);
}

// Whether choose_cache(m, asked, base_ms) can give more than `best`: the first context of the grid above it must be
// admissible, as the context it searches is the largest admissible one (the loss is monotone in the context, the
// premise of its bisection). The price of the whole choice (about ten contexts, each a plan) is then paid only where it
// can matter. kNoFit: not even the base context fits, the choice has no placement.
inline Reach reach_of(const CacheRule& r, const CacheModel& m, int64_t asked, double base_ms, int64_t best) {
    const int64_t base = std::min(r.base_ctx, asked);
    if (m.slots(base, base) <= 0) return Reach::kNoFit;
    const int64_t next = (best / r.grain + 1) * r.grain, hi = asked / r.grain * r.grain;
    if (next <= base / r.grain * r.grain) return Reach::kMore;  // the base context itself is above the best
    // choose_cache tries the asked context first and takes it where it is admissible, so that one counts as well: a
    // context just above the best can fail where the asked one passes
    if (next > hi) return Reach::kNoMore;
    return admits(r, m, base_ms, hi) || admits(r, m, base_ms, next) ? Reach::kMore : Reach::kNoMore;
}

// The reach of the choice at this very point (choose_here)
inline Reach reach_here(const CacheChoiceInput& in, int64_t best) {
    const CacheRule r = cache_rule();
    const CacheModel m = cache_model(in);
    return reach_of(r, m, in.limits.max_ctx, base_price(r, m, in.limits.max_ctx), best);
}

// The reach of the choice with the head as a variant (choose_with_head): that of the better variant, each against the
// faster base of both
inline Reach reach_with_head(const CacheChoiceInput& on, int64_t best) {
    const CacheRule r = cache_rule();
    const CacheChoiceInput off = without_head(on);  // the models hold references to their inputs
    const CacheModel m_on = cache_model(on), m_off = cache_model(off);
    const double base_ms = head_base_ms(m_on, m_off, on.limits.max_ctx);
    const Reach a = base_price(r, m_on, on.limits.max_ctx) > 0.0 ? reach_of(r, m_on, on.limits.max_ctx, base_ms, best)
                                                                 : Reach::kNoFit;
    const Reach b = base_price(r, m_off, on.limits.max_ctx) > 0.0 ? reach_of(r, m_off, on.limits.max_ctx, base_ms, best)
                                                                  : Reach::kNoFit;
    if (a == Reach::kMore || b == Reach::kMore) return Reach::kMore;
    return a == Reach::kNoMore || b == Reach::kNoMore ? Reach::kNoMore : Reach::kNoFit;
}

// What the walk of best_at_or_below has so far
struct Walk {
    HeadChoice best;
    bool any = false;
};

// The agent counts of one point of the lattice; true where a start fits at it
template <class Choose, class ReachFn>
bool walk_point(size_t f, int most, CacheChoiceInput& at, Walk& w, Choose choose, ReachFn reach) {
    bool fits = false;
    at.limits.free_vram = f;
    for (int n = at.limits.seqs; n <= most; n++) {
        at.limits.seqs = n;
        const Reach rc = w.any ? reach(at, w.best.placement.ctx) : Reach::kMore;
        if (rc == Reach::kNoFit) break;
        if (rc == Reach::kNoMore) {  // a start that fits and gives no more than the best: not priced
            fits = true;
            continue;
        }
        const HeadChoice c = choose(at);
        if (c.placement.slots <= 0) break;  // a start that does not fit with these agents does not fit with more
        fits = true;
        if (!w.any || c.placement.ctx > w.best.placement.ctx) w.best = c, w.best.free_vram = f, w.best.seqs = n;
        w.any = true;
    }
    return fits;
}

// The best choice over the free memory of `in` and below, and over the agents of `in` up to `most`. The points lie on
// a lattice of an eighth of an expert slot of all layers, anchored at multiples of it and not at the card's own free
// memory: a larger card walks every point a smaller one walks, so it never gives less, and fewer agents (a start made
// for more agents runs with fewer) never give less. The first point with the largest context wins. The walk ends where
// no start fits, or at once where the asked context is reached. `choose` gives the HeadChoice at one point (with the
// reserve the engine takes there).
template <class Choose, class ReachFn>
HeadChoice best_at_or_below(const CacheChoiceInput& in, int most, Choose choose, ReachFn reach) {
    if (in.slot_step_bytes == 0) {
        HeadChoice c = choose(in);
        c.free_vram = in.limits.free_vram, c.seqs = in.limits.seqs;
        return c;
    }
    constexpr size_t kPointsPerSlot = 8;
    if (in.slot_step_bytes == 0) {
        HeadChoice direct = choose(in);
        direct.free_vram = in.limits.free_vram, direct.seqs = in.limits.seqs;
        return direct;
    }
    const size_t unit = std::max<size_t>(1, in.slot_step_bytes / kPointsPerSlot);
    CacheChoiceInput at = in;  // one copy for the whole walk: the plan and the price own tables
    const size_t top = in.limits.free_vram / unit * unit;
    Walk w;
    for (size_t f = top; f > 0 && (!w.any || w.best.placement.ctx < in.limits.max_ctx); f -= std::min(f, unit)) {
        at.limits.seqs = in.limits.seqs;
        if (!walk_point(f, most, at, w, choose, reach) && f != top)
            break;  // a start that does not fit here does not fit with less
    }
    if (!w.any) {  // nothing fits on the lattice: the card's own start decides
        w.best = choose(in);
        w.best.free_vram = in.limits.free_vram, w.best.seqs = in.limits.seqs;
    }
    return w.best;
}

// The cells that stay in VRAM for the context `found` (made on a smaller card or for more agents) on the card and for
// the agents of `in`: the placement of that context by number (cache_rule.h place_cache), so the limits of the card
// itself hold. The card has the memory the context was made for and more, so the context stays; no start there:
// `found` as it is. `base_ms` is the base the context was made against, on the card it was made for: the loss limit of
// that choice, which a start with more slots meets as well. The own base of this larger card is faster and would
// refuse the context the smaller card was allowed.
inline CachePlacement settle_here(const CacheChoiceInput& in, const CachePlacement& found, double base_ms) {
    CacheChoiceInput at = in;
    at.limits.max_ctx = found.ctx;
    const CacheRule rule = cache_rule();
    const CacheModel m = cache_model(at);
    CachePlacement p = place_cache(rule, m, found.ctx, base_ms);
    // The cells the smaller card kept may lie outside the candidates of this card (its policy and price kinks differ),
    // so there may be no admissible one among them: the found cells with this card's slots keep the limit too
    if (p.slots <= 0 || p.short_ms > base_ms / (1.0 - rule.loss_share) * (1.0 + 1e-9)) {
        const int slots = m.slots(found.ctx, found.hot);
        if (slots > 0) p = price_of(rule, m.price, found.ctx, found.hot, slots);
    }
    return p.slots > 0 && p.ctx == found.ctx ? p : found;
}

}  // namespace detail

// The context the request lowers to and the cells that stay in VRAM, for a context left on auto. The loss is measured
// on a card with its own plan: a short chat at the base context with the cache whole is the base. A plan that drops a
// requested head is no plan. A larger card never gives less context (detail::best_at_or_below), so the placement may
// come from a smaller card: `made_at_free` is the free memory it was made at, where its loss limit holds.
inline CachePlacement choose_placement(const CacheChoiceInput& in, size_t* made_at_free = nullptr,
                                       int* made_for_seqs = nullptr) {
    const HeadChoice c = detail::best_at_or_below(
        in, detail::most_agents(in),
        [](const CacheChoiceInput& at) { return HeadChoice{detail::choose_here(at), true, 0.0, 0.0, 0}; },
        [](const CacheChoiceInput& at, int64_t best) { return detail::reach_here(at, best); });
    if (made_at_free != nullptr) *made_at_free = c.free_vram;
    if (made_for_seqs != nullptr) *made_for_seqs = c.seqs;
    if (c.free_vram == in.limits.free_vram && c.seqs == in.limits.seqs) return c.placement;
    CacheChoiceInput made = in;  // the point the context was made at: its base is the limit
    made.limits.free_vram = c.free_vram, made.limits.seqs = c.seqs;
    return detail::settle_here(in, c.placement, base_ms_of(made));
}

// The head as a variant, with the same guarantee: the best choice at this free memory and below
inline HeadChoice choose_head_placement(const CacheChoiceInput& on) {
    HeadChoice c = detail::best_at_or_below(
        on, detail::most_agents(on),
        [](const CacheChoiceInput& at) { return choose_with_head(at, without_head(at), false); },
        [](const CacheChoiceInput& at, int64_t best) { return detail::reach_with_head(at, best); });
    if (c.free_vram != on.limits.free_vram || c.seqs != on.limits.seqs) {
        CacheChoiceInput made = on;  // the point the context was made at: the faster base of both variants is the limit
        made.limits.free_vram = c.free_vram, made.limits.seqs = c.seqs;
        const double base_ms = detail::head_base_ms(detail::cache_model(made), detail::cache_model(without_head(made)),
                                                    made.limits.max_ctx);
        c.placement = detail::settle_here(c.head ? on : without_head(on), c.placement, base_ms);
    }
    return c;
}

// What the rule gives at the lowest, over the free memory from in.limits.free_vram up (a setup knows the free memory
// only within a range). The rule never gives less on a larger card, so the lowest is the choice at the low end.
inline CachePlacement lowest_placement(const CacheChoiceInput& in, size_t) { return choose_placement(in); }

// The same with the head as a variant; `at_lowest` receives the choice
inline CachePlacement lowest_head_placement(const CacheChoiceInput& on, size_t, HeadChoice* at_lowest = nullptr) {
    const HeadChoice low = choose_head_placement(on);
    if (at_lowest != nullptr) *at_lowest = low;
    return low.placement;
}

// The placement of a context that was asked for by number
inline CachePlacement place_placement(const CacheChoiceInput& in) {
    return place_cache(detail::cache_rule(), detail::cache_model(in), in.limits.max_ctx);
}

}  // namespace tona::backend
