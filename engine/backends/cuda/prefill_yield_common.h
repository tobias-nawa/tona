// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the CUDA backends share when a long prefill gives way to the other conversations between two layers. The rule
// (budget, mean layer time, order of the hand-over) is core/prefill_yield.h, the same one HIP follows; the engines of
// Ornith, the Coder and Bolt each park what lives on in their own workspace and call hand_over().
#pragma once

#include <functional>
#include <utility>

#include "core/prefill_yield.h"

namespace tona::cuda {

// The server's hook inside a backend. A prefill of slot s hands the others the card; when they are done the slot is the
// prefill's again, and a prefill they start meanwhile does not give way in turn.
class PrefillYieldHook {
public:
    void set(const backend::PrefillYield& y) { hook_ = y; }
    // The longest stall of the others a CUDA prefill promises: the budget of the rule; a layer longer than that cannot
    // be split, so the stall is then one layer
    static double pause_ms() { return backend::kPrefillPauseMs; }

    backend::PrefillYield for_slot(std::function<void()> back_to_slot) {
        backend::PrefillYield y = hook_;
        if (!y.fn) return y;
        y.fn = [this, back = std::move(back_to_slot), fn = hook_.fn](double ms) {
            const backend::PrefillYield saved = std::exchange(hook_, {});
            fn(ms);
            hook_ = saved;
            back();
        };
        return y;
    }

private:
    backend::PrefillYield hook_;
};

}  // namespace tona::cuda
