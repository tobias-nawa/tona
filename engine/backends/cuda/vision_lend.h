// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The image encoder in the arena of the borrowed expert slots (Backend::lend_scratch): the plan that keeps the
// encoder's memory free only where that arena cannot take it, and the loan itself with the rules it is allowed under.
// Shared by the CUDA backends that borrow tail layers for their prefill.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "backends/cuda/plan.h"
#include "core/options.h"
#include "core/scratch_loan.h"

namespace tona::cuda {

// The limits the cache rule plans with: the whole encoder kept free, since the loan is known only after the plan (on a
// card where the loan is granted the rule can give up a little context for it)
inline OffloadLimits with_vision_reserved(OffloadLimits lim, const backend::CreateOptions& o) {
    lim.reserve_vram += static_cast<size_t>(std::max<int64_t>(o.vision_vram_bytes, 0));
    return lim;
}

template <class Plan>
struct VisionPlan {
    Plan op;
    OffloadLimits lim;
    size_t lend = 0;  // what lend_scratch may hand out (0: nothing, the plan keeps the whole encoder free)
};

// The plan with the encoder's held part kept free. `plan_at(limits)` plans (and lowers the context in `limits`), and
// `arena_min(plan)` is the least the borrowed arena holds under that plan. When the arena cannot take the lent part,
// the plan runs again with all of it kept free (core/options.h vision_kept_free).
template <class Plan, class PlanAt, class ArenaMin>
VisionPlan<Plan> plan_with_vision(const OffloadLimits& start, const backend::CreateOptions& o, PlanAt&& plan_at,
                                  ArenaMin&& arena_min) {
    const size_t vision = static_cast<size_t>(std::max<int64_t>(o.vision_vram_bytes, 0));
    const size_t lend = std::min(vision, static_cast<size_t>(std::max<int64_t>(o.vision_lend_bytes, 0)));
    VisionPlan<Plan> r{{}, start, lend};
    r.lim.reserve_vram += vision - lend;
    r.op = plan_at(r.lim);
    const int64_t kept = backend::vision_kept_free(static_cast<int64_t>(vision), static_cast<int64_t>(lend),
                                                   static_cast<int64_t>(arena_min(r.op)));
    if (lend > 0 && kept > static_cast<int64_t>(vision - lend)) {  // the arena cannot take it: all of it stays free
        r.lim = start;
        r.lim.reserve_vram += static_cast<size_t>(kept);
        r.op = plan_at(r.lim);
        r.lend = 0;
    }
    return r;
}

// Opens the loan for the larger of what the image encoder and the page reader may ask for (the reader costs nothing at
// rest: it only borrows between passes); returns the bytes the lendable block has to be able to hold
inline size_t allow_loan(backend::ScratchLoan& loan, size_t vision_lend, const backend::CreateOptions& o) {
    const size_t reader = static_cast<size_t>(std::max<int64_t>(o.reader_lend_bytes, 0));
    loan.allow(vision_lend);
    loan.allow_extra(reader);
    return std::max(vision_lend, reader);
}

}  // namespace tona::cuda
