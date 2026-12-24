// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a drafter costs and gives on a card that holds the experts of a layer in a cache of slots (cache_rule.h). A
// drafter takes VRAM (its weights, its cache) and so slots away, and a verify pass is wider than a plain step, so it
// touches more experts and misses more the fewer slots there are. Its gain is measured per model and text class
// (models/drafter_gain.h); this file turns it into a price in milliseconds per token that the cache rule compares with
// the price of a plain start, so the drafter is one more dimension of the same loss rule and no switch of its own.
// No model names; host-only.
#pragma once

#include <algorithm>
#include <cstdio>

#include "core/memory/cache_rule.h"
#include "models/drafter_gain.h"

namespace tona::backend {

// A plain step is resident time plus the time of its misses; the part that misses is what a wider pass multiplies
inline double miss_share(const StepPrice& plain, int all_slots, int slots) {
    const double step = plain.step_ms(slots);
    return step > 0 ? std::max(0.0, 1.0 - plain.step_ms(all_slots) / step) : 0.0;
}

// The price per token of a decode with the drafter: pass_ms(slots) / tokens_per_pass, with
//   pass_ms(slots) = plain(slots) * (1 + width * c * miss_share(slots)) + extra_ms
// and c from the measured pass ratio at the slot count of the measurement, taken with the same price, so a wrong
// absolute rate cancels there. `all_slots` is the slot count at which no pick misses. Cells read over the link are read
// once per pass by full attention, so a token pays its share of them; sparse attention (cold_cell_cap > 0) picks its
// cells per token, so each token pays its own read and the cap stays what it is.
inline StepPrice drafter_price(const StepPrice& plain, int all_slots, const DrafterGain& g, double extra_ms = 0.0) {
    const double share_at = miss_share(plain, all_slots, g.at_slots);
    const double c = (g.width > 0 && share_at > 0) ? (g.pass_ratio - 1.0) / (g.width * share_at) : 0.0;
    const double per_pass = std::max(1.0, g.tokens_per_pass);
    const bool per_token = plain.cold_cell_cap > 0;
    return {[=](int slots) {
                const double step = plain.step_ms(slots);
                return (step * (1.0 + g.width * c * miss_share(plain, all_slots, slots)) + extra_ms) / per_pass;
            },
            per_token ? plain.cold_ms_per_cell : plain.cold_ms_per_cell / per_pass, plain.cold_cell_cap};
}

// Today a head that fits runs. The start turns it off only where plain decode is more than `keep` faster per token, so
// a difference inside the accuracy of the inputs changes nothing.
inline bool drafter_keeps(double on_ms_per_token, double off_ms_per_token, double keep = 0.05) {
    return on_ms_per_token <= off_ms_per_token * (1.0 + keep);
}

inline void log_drafter_choice(bool on, double on_ms_per_token, double off_ms_per_token) {
    std::fprintf(stderr, "drafter: %s (%.1f tok/s with it, %.1f tok/s without, as the plans of both give them)\n",
                 on ? "on" : "off", 1e3 / on_ms_per_token, 1e3 / off_ms_per_token);
}

}  // namespace tona::backend
