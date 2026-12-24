// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Lowers the context a backend plans for until the dense weights and the cache of all conversations fit the card, the
// way the HIP planners clamp it (models/inkling/vram_plan.h, ministral3/backend.hip): a start with less context is
// better than a start that fails, and the server reports the gap (apps/tona_server.cpp "context: X of Y requested fit
// in VRAM", /status). Host-only, no CUDA headers, so it is unit-tested without a card.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "core/memory/cache_rule.h"

namespace tona::cuda {

// Below this the cache is too small for any chat; the start fails as before
constexpr int64_t kMinFitCtx = 2048;
// The context is lowered in steps of this many positions, as the planners of the HIP backend round it
constexpr int64_t kFitCtxGrain = backend::kCtxGrain;

// plan(lim) as it is when the dense part fits. When it does not, the largest context (a multiple of kFitCtxGrain, at
// least kMinFitCtx) that fits replaces lim.max_ctx and the plan is made again. When not even kMinFitCtx fits the first
// plan comes back unchanged and the caller reports it. The dense part grows with the context, so a bisection finds the
// limit; the plan of the result is checked by fits() once more.
template <class Limits, class PlanFn, class FitsFn>
auto plan_lowering_ctx(Limits& lim, PlanFn&& plan, FitsFn&& fits) -> decltype(plan(lim)) {
    auto first = plan(lim);
    if (fits(first)) return first;
    auto fits_at = [&](int64_t ctx) {
        Limits probe = lim;
        probe.max_ctx = ctx;
        return fits(plan(probe));
    };
    int64_t lo = kMinFitCtx, hi = lim.max_ctx / kFitCtxGrain * kFitCtxGrain;
    if (hi <= lo || !fits_at(lo)) return first;
    while (hi - lo > kFitCtxGrain) {  // fits at lo, not at hi (the first plan did not fit at the request)
        const int64_t mid = lo + (hi - lo) / 2 / kFitCtxGrain * kFitCtxGrain;
        (fits_at(mid) ? lo : hi) = mid;
    }
    lim.max_ctx = lo;
    return plan(lim);
}

// The line a start prints when the context was lowered; the server prints the gap again and /status carries it
inline void note_lowered_ctx(const char* backend, int64_t asked, int64_t got, int seqs) {
    if (got >= asked) return;
    std::fprintf(stderr,
                 "%s: context lowered from %lld to %lld (the dense weights and the cache of %d conversation(s) fit)\n",
                 backend, static_cast<long long>(asked), static_cast<long long>(got), seqs);
}

}  // namespace tona::cuda
