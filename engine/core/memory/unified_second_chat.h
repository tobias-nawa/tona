// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The start of a Mac with several conversations: the context the first one gets and the cells each further one reserves
// beside it, from one function that the engine's start (backends/metal/auto_ctx.h) and the setup (installer
// core/setup/unified_second_chat.cpp) both call. Metal has no expert slots, so the lone chat's context is the measure
// of what a reserve costs (second_chat.h choose_second_chat, budget kContextLossShare).
#pragma once

#include <algorithm>
#include <cstdint>

#include "core/memory/second_chat.h"

namespace tona::backend {

// Contexts in whole K, the unit `tona config set context` takes
inline constexpr int64_t kUnifiedCtxGrain = 1024;

struct UnifiedCtxCost {
    int64_t fixed = 0;    // bytes of a build that do not grow with the context
    int64_t per_pos = 0;  // bytes per context position, all planes of one conversation
};

// The largest context of whole grains, at most `asked`, that a start holding `held` bytes before its build fits into
// `usable`, less one grain: the cost comes from two small trial builds, so a buffer rounded up or sized past a floor
// can add bytes the trials did not see. At least one grain: a start that fits nothing gets the warning or the refusal
// of the pool check
inline int64_t unified_fit_ctx(int64_t asked, UnifiedCtxCost c, int64_t held, int64_t usable) {
    if (c.per_pos <= 0) return asked;
    const int64_t left = usable - held - c.fixed;
    const int64_t grains = left > 0 ? left / c.per_pos / kUnifiedCtxGrain : 0;
    return std::min(asked, std::max<int64_t>(1, grains - 1) * kUnifiedCtxGrain);
}

// What a start knows: the context asked, the bytes held before the build and the room, the cost of one conversation,
// the bytes a further conversation holds besides its planes (recurrent state, ring of the drafter), the conversations
struct UnifiedStart {
    int64_t asked = 0, held = 0, usable = 0;
    UnifiedCtxCost cost;
    int64_t agent_state = 0;
    int seqs = 1;
};

struct UnifiedPlan {
    int64_t ctx = 0;       // the first conversation's context with the reserve taken
    int64_t lone_ctx = 0;  // the context it would have alone
    SecondChat chat;       // the cells each further conversation reserves, 0: they take turns
};

// The context with each further conversation holding its state and `step` cells (0: nothing reserved)
inline int64_t unified_ctx_with(const UnifiedStart& q, int64_t step) {
    const int64_t reserve =
        step > 0 ? std::max(0, q.seqs - 1) * std::max<int64_t>(0, q.agent_state + step * q.cost.per_pos) : 0;
    return unified_fit_ctx(q.asked, {q.cost.fixed + reserve, q.cost.per_pos}, q.held, q.usable);
}

// The first KV step, else half of it, else none, as long as the lone chat keeps all but `budget` of its context
inline UnifiedPlan plan_unified_second_chat(const UnifiedStart& q, double budget, int64_t first_step) {
    const SecondChat sc = choose_second_chat([&](int64_t step) { return static_cast<int>(unified_ctx_with(q, step)); },
                                             nullptr, budget, first_step);
    return {unified_ctx_with(q, sc.step), unified_ctx_with(q, 0), sc};
}

}  // namespace tona::backend
