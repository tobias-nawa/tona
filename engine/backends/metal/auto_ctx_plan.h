// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The arithmetic of the automatic context (auto_ctx.h), without Metal, so host tests reach it
#pragma once

#include <algorithm>
#include <cstdint>

namespace tona::metal {

struct CtxCost {
    int64_t fixed = 0;    // bytes of a build that do not grow with the context
    int64_t per_pos = 0;  // bytes per context position, all slots
};

// The trial contexts: large enough that no pass buffer is clamped to the context, small next to any real one
inline constexpr int64_t kCtxTrialA = 4096, kCtxTrialB = 8192;
// Contexts in whole K, the unit `tona config set context` takes
inline constexpr int64_t kCtxGrain = 1024;

// The largest context of whole grains, at most asked, that a start holding `held` bytes before its build fits into
// `usable`; at least one grain: a start that fits nothing gets the warning or the refusal of pool_check.h
inline int64_t fit_ctx(int64_t asked, CtxCost c, int64_t held, int64_t usable) {
    if (c.per_pos <= 0) return asked;
    const int64_t left = usable - held - c.fixed;
    const int64_t fit = left > 0 ? left / c.per_pos / kCtxGrain * kCtxGrain : 0;
    return std::min(asked, std::max(kCtxGrain, fit));
}

}  // namespace tona::metal
