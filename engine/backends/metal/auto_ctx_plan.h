// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The arithmetic of the automatic context (auto_ctx.h), without Metal, so host tests reach it
#pragma once

#include <algorithm>
#include <cstdint>

#include "core/memory/unified_second_chat.h"

namespace tona::metal {

using CtxCost = backend::UnifiedCtxCost;

// The trial contexts: large enough that no pass buffer is capped by the context, small next to any real one; a buffer
// with a floor above them must not grow with the context (fit_ctx)
inline constexpr int64_t kCtxTrialA = 4096, kCtxTrialB = 8192;
// Contexts in whole K, the unit `tona config set context` takes
inline constexpr int64_t kCtxGrain = backend::kUnifiedCtxGrain;

// fit_ctx is the shared one (core/memory/unified_second_chat.h): the setup counts with it too
inline int64_t fit_ctx(int64_t asked, CtxCost c, int64_t held, int64_t usable) {
    return backend::unified_fit_ctx(asked, c, held, usable);
}

}  // namespace tona::metal
