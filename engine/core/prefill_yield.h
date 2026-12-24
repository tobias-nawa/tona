// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// When a prefill that runs layer by layer pauses for the other conversations. Pure host logic shared by every backend
// that yields at layer boundaries (HIP layered prefill, CUDA chunked prefill), so the rule is stated and tested once.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>

#include "base/env.h"
#include "core/backend_types.h"

namespace tona::backend {

// Longest stall of a running answer while a long prompt of another conversation is read (ms). Of Nielsen's three
// response-time limits, 0.1 s feels instant and 1 s keeps the flow of thought unbroken; a stall of a quarter second is
// seen as a hiccup, not as a stop. The maintainer's target for two conversations on one card.
inline constexpr double kPrefillPauseMs = 250;

// Deadline and cadence state shared across the groups of one Mega::prefill call.
struct PrefillYieldState {
    double budget_ms = 0;
    double slice_start_ms = 0;
    bool has_callback = false;
    bool fixed_window = false;
    int test_every = 0;  // TONA_PF_YIELD_TEST_EVERY: force full save/return/restore every k layers (no callback)
    int layers_since_yield = 0;
    int yields = 0;
    double overhead_ms = 0;

    bool enabled() const { return (has_callback && budget_ms > 0) || test_every > 0; }

    // True when the group should yield after completing layer `l` (of `nblocks`). Skips yielding right before a lone
    // tail layer (which skips attention and MoE and finishes in a few ms, cheaper than returning loans).
    // next_layer_ms: expected wall time of the next layer (0: ignore). A backend whose layers take tens of
    // milliseconds passes it so a pause ends within the budget instead of one layer after it.
    bool should_yield_layer(double now_ms, uint32_t l, uint32_t nblocks, bool next_is_tail,
                            double next_layer_ms = 0) const {
        if (!enabled() || l + 1 >= nblocks) return false;
        if (l + 2 == nblocks && next_is_tail) return false;
        if (test_every > 0 && layers_since_yield + 1 >= test_every) return true;
        return has_callback && budget_ms > 0 && (now_ms - slice_start_ms) + next_layer_ms >= budget_ms;
    }

    // Between groups no loan residual needs saving; yield whenever the slice deadline has expired.
    bool should_yield_group(double now_ms) const {
        return has_callback && budget_ms > 0 && (now_ms - slice_start_ms) >= budget_ms;
    }

    void note_layer() { layers_since_yield++; }

    void note_yield(double resume_now_ms, double ovh_ms) {
        slice_start_ms = resume_now_ms;
        layers_since_yield = 0;
        yields++;
        overhead_ms += ovh_ms;
    }
};

inline double yield_now_ms(const PrefillYield& y) {
    if (y.clock_ms) return y.clock_ms();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The state of one prefill call from the hook the server installed. The budget is the slice the server asks for,
// shortened to the longest stall the backend promises (PrefillYield::pause_ms, 0: none)
inline PrefillYieldState make_yield_state(const PrefillYield& y) {
    PrefillYieldState s;
    s.budget_ms = y.pause_ms > 0 ? std::min(y.budget_ms, y.pause_ms) : y.budget_ms;
    s.has_callback = static_cast<bool>(y.fn);
    s.fixed_window = y.fixed_window;
    s.test_every = static_cast<int>(std::max<int64_t>(0, tona::env::integer("TONA_PF_YIELD_TEST_EVERY", 0)));
    if (!s.enabled()) return s;
    s.slice_start_ms = yield_now_ms(y);
    return s;
}

}  // namespace tona::backend
