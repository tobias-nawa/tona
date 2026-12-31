// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The loan of device memory to the image encoder (Backend::lend_scratch), as one backend keeps it. Shared by the CUDA
// and HIP backends.
#pragma once

#include <cstddef>
#include <stdexcept>

namespace tona::backend {

// State of the loan of one backend. The arena is the pool of a prefill in progress (a yielded prefill included, which
// still sits on the stack of the engine thread) and the slots of the passes, so a loan is allowed only on the engine
// thread between them, once at a time.
class ScratchLoan {
public:
    void allow(size_t bytes) { allowed_ = bytes; }
    // A second user (the page reader) asks for more than the image encoder; the larger request wins, 0 changes nothing.
    // The arena still has to hold the request.
    void allow_extra(size_t bytes) { allowed_ = bytes > allowed_ ? bytes : allowed_; }
    // The arena to hand out, or null where nothing may be lent (not planned, or `bytes` more than the plan or the
    // arena)
    template <class Evict>
    void* lend(size_t bytes, void* arena, size_t arena_bytes, Evict&& evict) {
        if (allowed_ == 0 || bytes > allowed_ || bytes > arena_bytes || !arena) return nullptr;
        if (lent_ || prefilling_ > 0) throw std::logic_error("backend: scratch lent while the arena is in use");
        lent_ = true;
        evict();
        return arena;
    }
    void give_back() { lent_ = false; }
    bool lent() const { return lent_; }
    // Whether lend() would hand the arena out now (for a backend that has to copy state out before it does)
    bool can_lend() const { return allowed_ > 0 && !lent_ && prefilling_ == 0; }
    // A pass while the encoder works in the arena is a bug of the caller
    void check_pass() const {
        if (lent_) throw std::logic_error("backend: a pass while the image encoder holds the borrowed arena");
    }
    struct Prefill {
        explicit Prefill(ScratchLoan& l) : l_(l) {
            l_.check_pass();  // before anything of the prefill moves memory
            ++l_.prefilling_;
        }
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

}  // namespace tona::backend
