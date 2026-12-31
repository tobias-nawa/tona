// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The turn of a conversation on a backend whose slots swap their device state through the host (backend::Backend::
// slot_state_swap): two conversations are resident (their rows stay in the cache), but one pass at a time can run,
// and passing the turn costs a swap. The turn goes to the better priority at once and to an equal one when the turn is
// over (turn_over), so a swap is paid once per turn and not once per pass.
#include <chrono>
#include <cstdio>

#include "server/engine.h"

namespace tona::server {

// The conversation that should have the next turn: the current one stays unless a better priority waits or an equal one
// waits and the turn is over
Engine::Act* Engine::next_turn(Act* cur) {
    Act* other = nullptr;
    for (const auto& a : act_) {
        if (a->st->done || a.get() == cur) continue;
        const bool better = !other || a->job->prio() < other->job->prio() ||
                            (a->job->prio() == other->job->prio() && a->resumed_at < other->resumed_at);
        if (better) other = a.get();
    }
    if (!cur) return other;
    if (!other || !auto_preempt_ || cur->job->warm) return cur;
    const bool wins =
        other->job->prio() < cur->job->prio() || (other->job->prio() == cur->job->prio() && turn_over(*cur));
    return wins ? other : cur;
}

// The stream that runs now; changes `turn_slot_` and swaps the state when the turn passes on
Engine::Act* Engine::pick_turn() {
    Act* cur = nullptr;
    for (const auto& a : act_)
        if (!a->st->done && a->st->slot == turn_slot_) cur = a.get();
    Act* next = next_turn(cur);
    if (!next || next == cur) return next;
    const auto t0 = std::chrono::steady_clock::now();
    gen_.use_slot(next->st->slot);
    try {
        gen_.backend().load_slot();
    } catch (const std::exception& e) {
        // The swap stopped half way: the backend left the slot without a state on the device (never another
        // conversation's), so this one chat ends with the error and the other keeps its rows and its turn
        fprintf(stderr, "Turn swap failed: %s\n", e.what());
        if (cur) gen_.use_slot(cur->st->slot);
        fail_act(*next, e);
        std::erase_if(act_, [](const auto& a) { return !a->job; });
        return cur && cur->job ? cur : nullptr;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    gen_.switch_meter().observe_park(0.5 * s), gen_.switch_meter().observe_resume(0.5 * s);
    next->resumed_at = std::chrono::steady_clock::now();
    next->resume_passes = next->st->passes;
    next->resume_tokens = next->st->gen_tokens;
    turn_slot_ = next->st->slot;
    return next;
}

std::vector<Stream*> Engine::turn_streams() {
    if (!gen_.backend().slot_state_swap()) return live_streams();
    Act* a = pick_turn();
    return a ? std::vector<Stream*>{a->st.get()} : std::vector<Stream*>{};
}

}  // namespace tona::server
