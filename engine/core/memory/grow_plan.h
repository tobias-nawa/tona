// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The start when the expert slots and the cache share one pool of pages (docs/backends/cuda.md): the chat holds only
// the cells it uses, so a start gives the slots what the first step of the cache leaves, and the context is the
// largest one whose full cache still leaves the smallest slot count. Pure math over the planner of a model
// (CacheModel::slots), the same for every backend that moves pages. The rule of core/memory/cache_rule.h stays for
// the placement of a chat at its length (price_of); it no longer limits the context.
#pragma once

#include <algorithm>
#include <cstdint>

#include "core/memory/cache_choice.h"
#include "core/memory/kv_dynamic.h"

namespace tona::backend {

struct GrowRule {
    int64_t first_step = kDefaultKvStepInit;  // cells a chat holds before its cache grows (kv_step_init)
    int min_slots = 1;                        // experts a token uses per layer: fewer and every token misses
    int64_t grain = kCtxGrain;
};

struct GrowPlan {
    int64_t ctx = 0;        // the context: the largest whose full cache leaves min_slots (0: the start does not fit)
    int64_t hot_first = 0;  // cells of every layer in VRAM at the start (the first step of the cache)
    int slots_first = 0;    // expert slots per layer at the start: a chat within the first step runs with these
    int64_t hot_full = 0;   // cells in VRAM when the chat fills the context (the rest is pinned RAM)
    int slots_full = 0;     // expert slots per layer when it does
    double first_ms = 0.0;  // a chat within the first step, ms per token (the planner's price)
    double full_ms = 0.0;   // a chat that fills the context, ms per token
};

namespace detail {

// The most cells in VRAM at context `ctx` that keep `min_slots`; ctx when the whole cache does; 0 when even one grain
// does not. slots(ctx, hot) falls with hot, so the cut is found by halving.
inline int64_t hot_most(const CacheModel& m, const GrowRule& r, int64_t ctx) {
    if (m.slots(ctx, ctx) >= r.min_slots) return ctx;
    if (m.slots(ctx, r.grain) < r.min_slots) return 0;
    int64_t lo = r.grain, hi = ctx / r.grain * r.grain;  // lo keeps the slots, hi does not
    while (hi - lo > r.grain) {
        const int64_t mid = lo + (hi - lo) / 2 / r.grain * r.grain;
        (m.slots(ctx, mid) >= r.min_slots ? lo : hi) = mid;
    }
    return lo;
}

// The cells in VRAM that make a chat of length `len` cheapest, at most `cap`: the candidates are the ones of the rule
// (cache_rule.h placements: the policy's head and its halvings, the chat's length, the length less the cells a token
// reads cold) and the most the slots allow. `slots` of the answer is 0 where none keeps min_slots.
inline CachePlacement best_hot(const CacheModel& m, const GrowRule& r, int64_t ctx, int64_t len, int64_t cap) {
    CachePlacement best;
    const auto cold_cap = static_cast<int64_t>(m.price.cold_cell_cap);
    const auto try_hot = [&](int64_t hot) {
        hot = std::min(hot, cap) / r.grain * r.grain;
        if (hot < r.grain) return;
        const int slots = m.slots(ctx, hot);
        if (slots < r.min_slots) return;
        const double cells = static_cast<double>(std::max<int64_t>(0, len - hot));
        const double cold = m.price.cold_cell_cap > 0.0 ? std::min(cells, m.price.cold_cell_cap) : cells;
        const double ms = m.price.step_ms(slots) + m.price.cold_ms_per_cell * cold;
        if (best.slots <= 0 || ms < best.short_ms) best = {ctx, hot, slots, ms, ms, ms};
    };
    for (int64_t hot = std::min(m.hot_of(ctx), cap); hot >= r.grain; hot = hot / 2 / r.grain * r.grain) try_hot(hot);
    for (int64_t hot = cap; hot >= r.grain; hot = hot / 2 / r.grain * r.grain) try_hot(hot);
    try_hot(len);
    try_hot(len - cold_cap);
    return best;
}

// A chat can start at `ctx`: its first step and the slots it leaves fit, and the full cache keeps min_slots
inline bool grow_fits(const CacheModel& m, const GrowRule& r, int64_t ctx) {
    const int64_t first = std::min(ctx, kv_step_init(ctx, r.first_step));
    return m.slots(ctx, first) >= r.min_slots && hot_most(m, r, ctx) >= first;
}

}  // namespace detail

inline GrowPlan grow_plan(const CacheModel& m, const GrowRule& r, int64_t asked) {
    GrowPlan g;
    const int64_t base = std::min(kSmallestOfferedCtx, asked);
    if (!detail::grow_fits(m, r, base)) return g;
    int64_t lo = base / r.grain * r.grain, hi = asked / r.grain * r.grain;  // lo fits
    if (detail::grow_fits(m, r, hi)) {
        lo = hi;
    } else {
        while (hi - lo > r.grain) {
            const int64_t mid = lo + (hi - lo) / 2 / r.grain * r.grain;
            (detail::grow_fits(m, r, mid) ? lo : hi) = mid;
        }
    }
    g.ctx = lo;
    const int64_t most = detail::hot_most(m, r, g.ctx);
    const int64_t first = std::min(g.ctx, kv_step_init(g.ctx, r.first_step));
    const CachePlacement a = detail::best_hot(m, r, g.ctx, first, most), z = detail::best_hot(m, r, g.ctx, g.ctx, most);
    g.hot_first = a.hot, g.slots_first = a.slots, g.first_ms = a.short_ms;
    g.hot_full = z.hot, g.slots_full = z.slots, g.full_ms = z.short_ms;
    return g;
}

}  // namespace tona::backend
