// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where the KV cells of a model whose cache sits on the card lie, and how many positions that allows, when every cell
// that stays in VRAM takes expert slots away (Ornith family on CUDA). Same idea as the loss rule of Inkling
// (models/inkling/vram_plan.h): a short chat may lose at most `loss_share` of its decode speed against the base
// context; the price of the slots comes from a measured curve, the price of a cell read over the link from the
// measured host read rate. Host math only: the engine passes its own planner, the setup the engine's functions for its
// model, so both give the same number.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <tuple>

namespace tona::backend {

// The cost of one decode step in milliseconds
struct StepPrice {
    std::function<double(int slots)> step_ms;  // cache whole in VRAM, by the expert slots per layer (measured curve)
    double cold_ms_per_cell = 0.0;             // one cell of all layers read over the link in one step (bytes / rate)
    double cold_cell_cap = 0.0;  // most cells one token reads past the head (sparse attention); 0: all of them
};

// What a backend's planner gives for a context and the cells of it that stay in VRAM: the slots per layer, 0 when the
// start does not fit
using SlotsFn = std::function<int(int64_t ctx, int64_t hot)>;
// The cells the backend's policy keeps in VRAM for a context when the cache is split (kv_place.h KvPolicy)
using HotFn = std::function<int64_t(int64_t ctx)>;

// Contexts are tried in steps of this many positions
inline constexpr int64_t kCtxGrain = 256;

struct CacheRule {
    int64_t base_ctx = 0;       // the context a short chat is compared at (models/context_floors.h kSmallestOfferedCtx)
    double loss_share = 0.0;    // decode share a short chat may lose for more context (kContextLossShare)
    int64_t grain = kCtxGrain;  // contexts are tried in steps of this many positions
    // The length an agent's chat starts at (kAgentPromptTokens): the placement is chosen by what a chat of this length
    // costs, where the cold cells and the slots trade against each other. 0: the base context
    int64_t agent_ctx = 0;
};

struct CachePlacement {
    int64_t ctx = 0;
    int64_t hot = 0;  // cells of every layer in VRAM; hot >= ctx: the cache is whole
    int slots = 0;
    double short_ms = 0.0;  // a chat at the base context
    double full_ms = 0.0;   // a chat that fills the context
    double agent_ms = 0.0;  // a chat at the agent's length (CacheRule::agent_ctx), at most the context
    bool whole() const { return hot >= ctx; }
};

namespace detail {

inline CachePlacement price_of(const CacheRule& r, const StepPrice& p, int64_t ctx, int64_t hot, int slots) {
    const double cold = p.cold_ms_per_cell;
    const auto cells_past = [&](int64_t fill) {
        const double cold = static_cast<double>(std::max<int64_t>(0, fill - hot));
        return p.cold_cell_cap > 0.0 ? std::min(cold, p.cold_cell_cap) : cold;
    };
    const double step = p.step_ms(slots);
    const int64_t agent = std::min(ctx, r.agent_ctx > 0 ? r.agent_ctx : r.base_ctx);
    return {ctx,
            hot,
            slots,
            step + cold * cells_past(r.base_ctx),
            step + cold * cells_past(ctx),
            step + cold * cells_past(agent)};
}

}  // namespace detail

// The planner and the prices one choice works with
struct CacheModel {
    StepPrice price;
    SlotsFn slots;
    HotFn hot_of;
};

namespace detail {

// The cheaper of two placements of one context: by a chat at the agent's length, then a short chat, then a full one
inline bool cheaper(const CachePlacement& a, const CachePlacement& b) {
    return std::tie(a.agent_ms, a.short_ms, a.full_ms) < std::tie(b.agent_ms, b.short_ms, b.full_ms);
}

// Both placements of one context, priced; slots 0: the start does not fit that way
struct Pair {
    CachePlacement whole, split;
};
inline Pair placements(const CacheRule& r, const CacheModel& m, int64_t ctx) {
    Pair p;
    const int whole_slots = m.slots(ctx, ctx);
    if (whole_slots > 0) p.whole = price_of(r, m.price, ctx, ctx, whole_slots);
    // The split: the head the policy keeps and every halving of it down to one grain, and the kinks of the price. A
    // chat of length L reads min(L - hot, cap) cold cells: constant for hot <= L - cap, falling to zero at hot = L, and
    // the slots only fall as hot grows, so the best head is at one of those ends, for the agent's chat and the base
    // one. Fewer cells in the head give slots back (about a tenth of a slot per thousand cells) and cost cold reads, so
    // the best one is not the policy's, and it does not depend on where the halvings fall.
    const auto try_hot = [&](int64_t hot) {
        hot = hot / r.grain * r.grain;
        if (hot < r.grain || hot >= ctx) return;
        const int slots = m.slots(ctx, hot);
        if (slots <= 0) return;
        const CachePlacement c = price_of(r, m.price, ctx, hot, slots);
        if (p.split.slots <= 0 || cheaper(c, p.split)) p.split = c;
    };
    for (int64_t hot = std::min(m.hot_of(ctx), ctx); hot >= r.grain; hot = hot / 2 / r.grain * r.grain) try_hot(hot);
    const auto cap = static_cast<int64_t>(m.price.cold_cell_cap);
    for (const int64_t len : {r.agent_ctx > 0 ? r.agent_ctx : r.base_ctx, r.base_ctx}) {
        try_hot(len);
        try_hot(len - cap);
    }
    return p;
}

// The better admissible placement of one context, if there is one. `limit` is the most a short chat may take (rule a);
// a full chat must be within the share of the better placement (rule b).
inline bool best_placement(const CacheRule& r, const CacheModel& m, double limit, int64_t ctx, CachePlacement& out) {
    const Pair p = placements(r, m, ctx);
    const double best_full =
        std::min(p.whole.slots > 0 ? p.whole.full_ms : 1e300, p.split.slots > 0 ? p.split.full_ms : 1e300);
    const double full_limit = best_full / (1.0 - r.loss_share);
    const bool w_ok = p.whole.slots > 0 && p.whole.short_ms <= limit && p.whole.full_ms <= full_limit;
    const bool s_ok = p.split.slots > 0 && p.split.short_ms <= limit && p.split.full_ms <= full_limit;
    if (!w_ok && !s_ok) return false;
    out = (w_ok && (!s_ok || !cheaper(p.split, p.whole))) ? p.whole : p.split;
    return true;
}

// The price per token the loss is measured against: the fastest admissible start at the base context, whole or split
// (a chat at the base context fills it, so a short and a full chat are the same there); 0 where not even a whole cache
// fits, the rule is then undecided
inline double base_price(const CacheRule& r, const CacheModel& m, int64_t asked) {
    const int64_t base = std::min(r.base_ctx, asked);
    const Pair p = placements(r, m, base);
    if (p.whole.slots <= 0) return 0.0;
    return p.split.slots > 0 ? std::min(p.whole.short_ms, p.split.short_ms) : p.whole.short_ms;
}

}  // namespace detail

// The largest context up to `asked` (and the placement of its cells) such that
//   (a) a chat at the base context loses at most loss_share against the base context with the cache whole, and
//   (b) a chat that fills the context is within loss_share of the better of the two placements (whole, split) at
//       that context.
// `base_ms` is the price per token of the base the loss is measured against; 0: the fastest admissible start at the
// base context with this model's own price (a drafter on or off each has one, the better of both is the base of the
// card). The base
// context itself is always allowed. A placement that fails (a) or (b) is never taken, so a split cache is
// only offered where its cold cells cost less than the slots a whole cache would take.
inline CachePlacement choose_cache(const CacheRule& r, const CacheModel& m, int64_t asked, double base_ms = 0.0) {
    const int64_t base = std::min(r.base_ctx, asked);
    const int base_slots = m.slots(base, base);
    CachePlacement ok = detail::price_of(r, m.price, base, base, base_slots), probe;
    int64_t lo = base / r.grain * r.grain, hi = asked / r.grain * r.grain;  // lo is allowed, hi is tried first
    if (base_slots <= 0 || hi <= lo) return ok;
    const double limit = (base_ms > 0.0 ? base_ms : detail::base_price(r, m, asked)) / (1.0 - r.loss_share);
    if (detail::best_placement(r, m, limit, hi, probe)) return probe;
    while (hi - lo > r.grain) {
        const int64_t mid = lo + (hi - lo) / 2 / r.grain * r.grain;
        if (detail::best_placement(r, m, limit, mid, probe)) {
            lo = mid, ok = probe;
        } else {
            hi = mid;
        }
    }
    return ok;
}

// The placement of the cells of a context that was asked for by number (it is not lowered): the admissible one of
// choose_cache, else the one whose full chat is cheaper (the cells the user asked for must stay usable); slots 0: the
// start does not fit either way
inline CachePlacement place_cache(const CacheRule& r, const CacheModel& m, int64_t ctx, double base_ms = 0.0) {
    const int64_t base = std::min(r.base_ctx, ctx);
    const int base_slots = m.slots(base, base);
    CachePlacement out;
    if (base_slots > 0 &&
        detail::best_placement(r, m, (base_ms > 0.0 ? base_ms : detail::base_price(r, m, ctx)) / (1.0 - r.loss_share),
                               ctx, out))
        return out;
    const detail::Pair p = detail::placements(r, m, ctx);
    if (p.split.slots <= 0 || (p.whole.slots > 0 && p.whole.full_ms <= p.split.full_ms)) return p.whole;
    return p.split;
}

}  // namespace tona::backend
