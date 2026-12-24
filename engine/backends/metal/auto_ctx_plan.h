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

// The trial contexts: large enough that no pass buffer is capped by the context, small next to any real one; a buffer
// with a floor above them must not grow with the context (fit_ctx)
inline constexpr int64_t kCtxTrialA = 4096, kCtxTrialB = 8192;
// Contexts in whole K, the unit `tona config set context` takes
inline constexpr int64_t kCtxGrain = 1024;

// The largest context of whole grains, at most asked, that a start holding `held` bytes before its build fits into
// `usable`, less one grain: the cost comes from two small trial builds, so a buffer rounded up or sized past a floor
// can add bytes the trials did not see (25 MB on Ornith at 256K before pass.mm sized its parts by kernel,
// research/measurements/2026-12-24-mac-auto-context.md); one grain is 12 MB on Ornith and 4.6 MB on Bolt. At least one
// grain: a start that fits nothing gets the warning or the refusal of pool_check.h
inline int64_t fit_ctx(int64_t asked, CtxCost c, int64_t held, int64_t usable) {
    if (c.per_pos <= 0) return asked;
    const int64_t left = usable - held - c.fixed;
    const int64_t grains = left > 0 ? left / c.per_pos / kCtxGrain : 0;
    return std::min(asked, std::max<int64_t>(1, grains - 1) * kCtxGrain);
}

}  // namespace tona::metal
