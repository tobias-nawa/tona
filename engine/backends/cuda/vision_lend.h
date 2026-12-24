// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The image encoder in the arena of the borrowed expert slots (Backend::lend_scratch): the plan that keeps the
// encoder's memory free only where that arena cannot take it, and the loan itself with the rules it is allowed under.
// Shared by the CUDA backends that borrow tail layers for their prefill.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "backends/cuda/plan.h"
#include "core/options.h"

namespace tona::cuda {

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

// State of the loan of one backend. The arena is the pool of a prefill in progress (a yielded prefill included, which
// still sits on the stack of the engine thread) and the slots of the passes, so a loan is allowed only on the engine
// thread between them, once at a time.
class ScratchLoan {
public:
    void allow(size_t bytes) { allowed_ = bytes; }
    // The arena to hand out, or null where nothing may be lent (not planned, or `bytes` more than the plan or the
    // arena)
    template <class Evict>
    void* lend(size_t bytes, void* arena, size_t arena_bytes, Evict&& evict) {
        if (allowed_ == 0 || bytes > allowed_ || bytes > arena_bytes || !arena) return nullptr;
        if (lent_ || prefilling_ > 0) throw std::logic_error("CUDA backend: scratch lent while the arena is in use");
        lent_ = true;
        evict();
        return arena;
    }
    void give_back() { lent_ = false; }
    // A pass while the encoder works in the arena is a bug of the caller
    void check_pass() const {
        if (lent_) throw std::logic_error("CUDA backend: a pass while the image encoder holds the borrowed arena");
    }
    struct Prefill {
        explicit Prefill(ScratchLoan& l) : l_(l) { ++l_.prefilling_; }
        ~Prefill() { --l_.prefilling_; }
        Prefill(const Prefill&) = delete;
        Prefill& operator=(const Prefill&) = delete;

    private:
        ScratchLoan& l_;
    };

private:
    size_t allowed_ = 0;
    bool lent_ = false;
    int prefilling_ = 0;
};

}  // namespace tona::cuda
