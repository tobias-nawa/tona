// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/lone_cost.h"

#include <cstdio>

#include "core/memory/second_chat.h"
#include "core/memory/start_terms.h"
#include "core/setup/ornith_plan.h"
#include "core/setup/q4_rule.h"

namespace tona::install {

namespace be = tona::backend;

namespace {
constexpr int64_t kAskedCtx = 262144;  // the largest context the setup offers (kv_plan.cpp kTopContext)
}

std::optional<LoneCost> lone_cost_of(const RuleStart& one, const RuleStart& many, int agents, int64_t asked) {
    double base_ms = 0.0;
    if (one.head) {
        const be::CacheChoiceInput off = be::without_head(one.choice);
        base_ms = be::detail::head_base_ms(be::detail::cache_model(one.choice), be::detail::cache_model(off), asked);
    } else {
        base_ms = be::base_ms_of(one.choice);
    }
    be::HeadChoice hc;
    if (many.head) {
        hc = be::choose_head_placement(many.choice);
    } else {
        hc.placement = be::choose_placement(many.choice), hc.head = false;
    }
    const be::CachePlacement pl = hc.placement;
    if (pl.slots <= 0 || base_ms <= 0.0) return std::nullopt;
    const be::CacheChoiceInput use = many.head && !hc.head ? be::without_head(many.choice) : many.choice;
    const be::RuleLimits rl{pl.ctx, many.choice.limits.free_vram, many.choice.limits.reserve_vram, agents,
                            many.head && hc.head};
    const int64_t first_step = many.limits->seq_step;
    int64_t hot_alone = -1;
    // the slots the lone chat keeps when each further conversation reserves `step` cells, at the cells it held alone
    const auto slots_of = [&](int64_t step) {
        many.limits->seq_step = step;
        const be::CachePlanView v = use.plan(rl, pl.hot, false);
        if (step == 0) hot_alone = v.kv_hot;
        return v.dense_fits && v.kv_hot == hot_alone ? v.slots_per_layer : 0;
    };
    const int base_slots = slots_of(0);
    if (base_slots <= 0) {
        many.limits->seq_step = first_step;
        return std::nullopt;
    }
    const be::SecondChat c = be::choose_second_chat(slots_of, nullptr, tona::kContextLossShare, first_step);
    const int slots = slots_of(c.step);
    many.limits->seq_step = first_step;
    if (slots <= 0) return std::nullopt;
    const be::CacheRule rule{tona::kSmallestOfferedCtx, tona::kContextLossShare, be::kCtxGrain,
                             tona::kAgentPromptTokens};
    return LoneCost{base_ms, be::detail::price_of(rule, use.price, pl.ctx, pl.hot, slots).short_ms};
}

std::optional<LoneCost> lone_cost(const Settings& s, int agents, int64_t asked) {
    if (s.backend != "cuda" || agents < 1) return std::nullopt;
    if (ornith_rule_applies(s.backend, s.model)) return ornith_lone_cost(s, agents, asked);
    if (const Q4File* f = q4_file_of(s.model)) return q4_lone_cost(s, *f, agents, asked);
    return std::nullopt;
}

int agents_within_loss(const Settings& s, int have) {
    int n = have;
    while (n > 1) {
        const std::optional<LoneCost> c = lone_cost(s, n, kAskedCtx);
        if (!c || c->loss() <= tona::kContextLossShare) break;
        n--;
    }
    return n;
}

bool agents_cost_too_much(const Settings& s, int agents) {
    const std::optional<LoneCost> c = lone_cost(s, agents, kAskedCtx);
    return c && c->loss() > tona::kContextLossShare;
}

std::string agents_cost_note(const Settings& s) {
    if (s.seqs < 2) return "";
    const std::optional<LoneCost> c = lone_cost(s, s.seqs, kAskedCtx);
    if (!c || c->loss() <= tona::kContextLossShare) return "";
    char buf[160];
    std::snprintf(buf, sizeof buf, "with %d agents a short chat is about %.0f%% slower than with one", s.seqs,
                  100.0 * c->loss());
    return buf;
}

}  // namespace tona::install
