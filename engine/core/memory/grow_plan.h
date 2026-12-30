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
#include "core/memory/drafter_choice.h"
#include "core/memory/kv_dynamic.h"
#include "core/memory/page_split.h"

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

// What the pages round: every range (the gate, up and down slots of a layer, the cache of a layer) is mapped in whole
// granules, so its last page is part empty. The planner counts bytes; this counts pages.
struct PageShape {
    size_t granule = 0;           // cuMemGetAllocationGranularity (queried; 2 MiB on most cards); 0: no pages
    int slot_layers = 0;          // layers with expert slots
    int slot_ranges = 3;          // ranges per layer: gate, up, down apart (3), or one record per expert (1)
    size_t slot_range_bytes = 0;  // bytes of one slot in one range (a third of the expert, or the whole expert)
    int kv_buffers = 0;           // cache ranges: one per attention layer, or one per agent
    size_t kv_cell_bytes = 0;     // bytes of one cell of one range
    bool split = false;           // one record per expert, and the layers share the pages unevenly (page_split.h)
};

inline size_t round_up_to(size_t bytes, size_t unit) { return unit == 0 ? bytes : (bytes + unit - 1) / unit * unit; }

// Bytes that the pages of `slots` expert slots per layer and `hot` cells of the cache take
inline size_t page_bytes(const PageShape& p, int slots, int64_t hot) {
    const size_t s = static_cast<size_t>(p.slot_layers) * p.slot_ranges *
                     round_up_to(static_cast<size_t>(slots) * p.slot_range_bytes, p.granule);
    const size_t k = static_cast<size_t>(p.kv_buffers) *
                     round_up_to(static_cast<size_t>(std::max<int64_t>(0, hot)) * p.kv_cell_bytes, p.granule);
    return s + k;
}

namespace detail {

// The slots of the average layer when the layers share the pages that the bytes buy (page_split.h): the planner's slots
// at most, rounded to the nearest. Matches pool_kv_budget_layers (per-buffer granule rounding before subtracting from
// total floor pages). Returns 0 when the pages do not give a slot to every layer.
inline int split_slots(const PageShape& p, int planned, size_t budget, size_t kv_bytes) {
    if (p.granule == 0 || p.slot_layers <= 0) return 0;
    const size_t bufs = static_cast<size_t>(p.kv_buffers);
    const size_t per_buf = bufs == 0 ? 0 : (kv_bytes + bufs - 1) / bufs;
    const size_t kv_pages = bufs * (round_up_to(per_buf, p.granule) / p.granule);
    const size_t total_pages = budget / p.granule;
    if (total_pages <= kv_pages) return 0;
    const int pages = static_cast<int>(total_pages - kv_pages);
    const PageSplit sp = split_pages(pages, p.slot_layers, p.slot_range_bytes, p.granule, 1);
    if (sp.pages.empty()) return 0;
    return std::min(planned, (sp.total_slots + p.slot_layers / 2) / p.slot_layers);
}

}  // namespace detail

// The model with the rounding of its pages counted: the most slots per layer whose pages fit the bytes that the
// planner gave to the slots and the cache (it counted them whole). `planner_slot_bytes` = bytes of one slot of every
// layer.
inline CacheModel paged_model(const CacheModel& m, const PageShape& p, size_t planner_slot_bytes) {
    if (p.granule == 0) return m;
    CacheModel out = m;
    out.slots = [m, p, planner_slot_bytes](int64_t ctx, int64_t hot) {
        const int planned = m.slots(ctx, hot);
        if (planned <= 0) return planned;
        const int64_t cells = std::min(hot, ctx);
        const size_t kv = static_cast<size_t>(p.kv_buffers) * static_cast<size_t>(cells) * p.kv_cell_bytes;
        const size_t budget = static_cast<size_t>(planned) * planner_slot_bytes + kv;
        if (p.split) return detail::split_slots(p, planned, budget, kv);
        int lo = 0, hi = planned;  // lo fits (no slot needs no page), hi is the planner's
        if (page_bytes(p, hi, cells) <= budget) return hi;
        while (hi - lo > 1) {
            const int mid = lo + (hi - lo) / 2;
            (page_bytes(p, mid, cells) <= budget ? lo : hi) = mid;
        }
        return lo;
    };
    return out;
}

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

// The cells in VRAM that make a chat of length `len` cheapest. The chat holds `len` cells and no more, so the planner
// is asked for a context of `len` (the head's own cache, which stays whole in VRAM, is that long too). The candidates
// are the rule's (cache_rule.h placements: the policy's head and its halvings, the chat's length, the length less the
// cells a token reads cold) and the most the slots allow. `slots` of the answer is 0 where none keeps min_slots.
inline CachePlacement best_hot(const CacheModel& m, const GrowRule& r, int64_t len) {
    CachePlacement best;
    const int64_t cap = hot_most(m, r, len);
    const auto cold_cap = static_cast<int64_t>(m.price.cold_cell_cap);
    const auto try_hot = [&](int64_t hot) {
        hot = std::min(hot, cap) / r.grain * r.grain;
        if (hot < r.grain) return;
        const int slots = m.slots(len, hot);
        if (slots < r.min_slots) return;
        const double cells = static_cast<double>(std::max<int64_t>(0, len - hot));
        const double cold = m.price.cold_cell_cap > 0.0 ? std::min(cells, m.price.cold_cell_cap) : cells;
        const double ms = m.price.step_ms(slots) + m.price.cold_ms_per_cell * cold;
        // Prefer larger hot on equal ms so already-paid KV granules are not wasted on sparse-attention models.
        if (best.slots <= 0 || ms < best.short_ms || (ms == best.short_ms && hot > best.hot))
            best = {len, hot, slots, ms, ms, ms};
    };
    for (int64_t hot = std::min(m.hot_of(len), cap); hot >= r.grain; hot = hot / 2 / r.grain * r.grain) try_hot(hot);
    for (int64_t hot = cap; hot >= r.grain; hot = hot / 2 / r.grain * r.grain) try_hot(hot);
    try_hot(len);
    try_hot(len - cold_cap);
    return best;
}

// A chat can start at `ctx`: it can run at its first step, and the full cache keeps min_slots
inline bool grow_fits(const CacheModel& m, const GrowRule& r, int64_t ctx) {
    const int64_t first = std::min(ctx, kv_step_init(ctx, r.first_step));
    return m.slots(first, first) >= r.min_slots && hot_most(m, r, ctx) >= first;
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
    // Note: passing len = first asks the planner for max_ctx = first, which underestimates fixed max_ctx allocations
    // such as qwen4exp's idx_pool (allocated for g.ctx in q4_seq.cu / q4_mtp_slots.cu).
    const CachePlacement a = detail::best_hot(m, r, std::min(g.ctx, kv_step_init(g.ctx, r.first_step)));
    const CachePlacement z = detail::best_hot(m, r, g.ctx);
    g.hot_first = a.hot, g.slots_first = a.slots, g.first_ms = a.short_ms;
    g.hot_full = z.hot, g.slots_full = z.slots, g.full_ms = z.short_ms;
    return g;
}

// The start with the drafter's head as a variant (cache_choice.h choose_with_head): each variant has its own best
// context; the one that reaches more of it wins, at equal context the head stays unless plain decode is faster by the
// margin of drafter_keeps. `off` is the model with the head left out; the same without a head.
struct GrowChoice {
    GrowPlan plan;
    bool head = true;
};

inline GrowChoice grow_choose(const CacheModel& on, const CacheModel& off, const GrowRule& r, int64_t asked) {
    GrowChoice c{grow_plan(on, r, asked), true};
    const GrowPlan p = grow_plan(off, r, asked);
    if (c.plan.ctx <= 0 || p.ctx > c.plan.ctx ||
        (p.ctx == c.plan.ctx && p.ctx > 0 && !drafter_keeps(c.plan.first_ms, p.first_ms)))
        c = {p, false};
    return c;
}

// Evaluate the moving-page grow choice for a CacheChoiceInput (with optional head variant).
inline GrowChoice eval_grow_choice(const CacheChoiceInput& on, const PageShape& pages, const GrowRule& rule,
                                   int64_t asked) {
    const bool has_head = on.price_without_head.has_value();
    const CacheChoiceInput off = without_head(on);  // the models hold references to their inputs
    const CacheModel m_on = paged_model(detail::cache_model(on), pages, on.slot_step_bytes);
    const CacheModel m_off = paged_model(detail::cache_model(off), pages, on.slot_step_bytes);
    return has_head ? grow_choose(m_on, m_off, rule, asked) : GrowChoice{grow_plan(m_on, rule, asked), false};
}

}  // namespace tona::backend
