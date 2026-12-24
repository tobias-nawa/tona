// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Whether a chat that starts now runs together with the one that is running or takes turns with it, decided at the
// moment it starts and not in the plan (core/memory/second_chat.h decides for a plan that reserves for it). A chat that
// does not exist holds nothing, so the lone chat has the context and the expert slots of one agent; the new one needs
// its state and the first step of its cache. It runs at once when that is free now, else when the expert slots can give
// back what is missing while the lone chat stays inside the loss share (the first step, else half of it, as the plan's
// ladder), else it takes turns. Pure arithmetic: the CUDA growth tick, HIP's slot activation and Metal's
// activate_slot call it with their own measure of what is free.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>

#include "core/memory/kv_dynamic.h"
#include "core/memory/second_chat.h"

namespace tona::backend {

struct SecondChatNow {
    int64_t free_bytes = 0;   // free now, after the reserve the backend keeps for the desktop and the driver
    int slots = 0;            // expert slots per layer the lone chat holds now; 0 where the model has none (Metal)
    int min_slots = 0;        // the fewest slots that keep the tokens running: slots never go below it
    int64_t slot_bytes = 0;   // bytes one slot frees across all layers; 0: slots cannot be given back
    int64_t state_bytes = 0;  // what the new chat holds beside its cache: state, rollback rows, drafter ring
    int64_t cell_bytes = 0;   // bytes of one cache cell of the new chat
};

struct SecondChatAdmit {
    SecondChat chat;      // together() when it runs at once
    int slots_given = 0;  // slots of the lone chat the new one takes (0 when the free memory is enough)
};

namespace detail {

// The slots the lone chat keeps when the new chat takes `step` cells and its state; 0: it does not fit (it would go
// under the minimum or the slots cannot give back what is missing)
inline int slots_after(const SecondChatNow& n, int64_t step) {
    const int64_t need = n.state_bytes + step * n.cell_bytes;
    if (need <= n.free_bytes) return std::max(1, n.slots);
    if (n.slot_bytes <= 0 || n.slots <= 0) return 0;
    const int64_t give = (need - n.free_bytes + n.slot_bytes - 1) / n.slot_bytes;
    const int left = n.slots - static_cast<int>(std::min<int64_t>(give, n.slots));
    return left >= std::max(1, n.min_slots) ? left : 0;
}

}  // namespace detail

// `step_ms(slots)`: the price of a decode step by slots (null: the share of slots given back stands in, as in
// choose_second_chat); `budget`: the loss share (kContextLossShare); `first_step`: the plan's first KV step
inline SecondChatAdmit admit_second_chat(const SecondChatNow& n, const std::function<double(int)>& step_ms,
                                         double budget, int64_t first_step = kDefaultKvStepInit) {
    // slots_of(0) is what the lone chat holds now; an empty pool with no slots at all has nothing to compare
    const auto slots_of = [&](int64_t step) { return step == 0 ? std::max(1, n.slots) : detail::slots_after(n, step); };
    SecondChatAdmit out;
    out.chat = choose_second_chat(slots_of, step_ms, budget, first_step);
    if (out.chat.together()) out.slots_given = std::max(1, n.slots) - slots_of(out.chat.step);
    return out;
}

}  // namespace tona::backend
