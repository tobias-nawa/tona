// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The rule for a second conversation (core/memory/second_chat.h) as the planners of every model see it: after the
// reserve is chosen, the lone chat starts as it would alone and loses at most the loss share of its expert slots.
#pragma once

#include "backends/cuda/kv_plan.h"
#include "testing/test_support.h"

namespace tona::cuda::test_lone {

// `lim` is the card with one conversation; plan_fn(limits) the model's planner. Returns the chosen case.
template <class PlanFn>
backend::SecondChat expect_lone_chat_keeps(OffloadLimits lim, PlanFn&& plan_fn) {
    lim.seqs = 1;
    auto one = plan_fn(lim);
    const OffloadPlan b1 = base_of(one);
    lim.seqs = 2;
    const backend::SecondChat c = choose_seq_step(lim, plan_fn, nullptr, kContextLossShare);
    auto two = plan_fn(lim);
    const OffloadPlan b2 = base_of(two);
    if (!b1.dense_fits) return c;
    EXPECT(b2.dense_fits && b2.max_ctx == b1.max_ctx && b2.mtp_enabled == b1.mtp_enabled);
    EXPECT(b2.slots_per_layer <= b1.slots_per_layer);
    EXPECT(static_cast<double>(b2.slots_per_layer) >= (1.0 - kContextLossShare) * b1.slots_per_layer - 1e-9);
    if (!c.together()) EXPECT(b2.slots_per_layer == b1.slots_per_layer);
    return c;
}

}  // namespace tona::cuda::test_lone
