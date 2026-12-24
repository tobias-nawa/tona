// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Whether a second conversation runs at the same time as the first or takes turns with it, decided once for the setup
// text, the start log and the plans. The first conversation is planned at the full context and keeps every expert slot
// that a lone chat would have; the others reserve a first KV step and their state out of what the first one would
// otherwise use. That reserve counts against the same loss share as the context and the pass width (a short chat may
// lose at most `budget` of its decode speed), so it is taken only while the lone chat stays inside it: the first KV
// step, else half of it, else none, and then the second conversation takes turns through the park path.
#pragma once

#include <cstdint>
#include <functional>

#include "core/memory/kv_dynamic.h"

namespace tona::backend {

struct SecondChat {
    int64_t step = 0;  // cells each further conversation reserves; 0: nothing, it takes turns
    bool together() const { return step > 0; }
};

// slots_of(step): what the lone chat keeps when each further conversation reserves `step` cells (0: no reserve; <= 0
// result: the start does not fit): its expert slots per layer, or its context where a backend has no expert slots
// (Metal, backends/metal/auto_ctx.h). step_ms(slots): the cost of a decode step by slots, null when
// no curve exists (then the share of slots the reserve takes stands in: a miss costs at most what the slot held).
inline SecondChat choose_second_chat(const std::function<int(int64_t)>& slots_of,
                                     const std::function<double(int)>& step_ms, double budget,
                                     int64_t first_step = kDefaultKvStepInit) {
    const int base = slots_of(0);
    if (base <= 0) return {first_step};
    const auto loss = [&](int slots) {
        if (step_ms) return step_ms(slots) / step_ms(base) - 1.0;
        return 1.0 - static_cast<double>(slots) / base;
    };
    for (int64_t step = first_step; step >= first_step / 2 && step > 0; step /= 2) {
        const int slots = slots_of(step);
        if (slots > 0 && loss(slots) <= budget) return {step};
    }
    return {0};
}

inline const char* second_chat_text(const SecondChat& c) {
    return c.together() ? "two chats at the same time" : "two chats take turns";
}

}  // namespace tona::backend
