// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// An exception must not leave an OpenMP region (the program would terminate): the body of each iteration runs inside
// run(), the first exception is kept, and rethrow() raises it after the region. A failing pread of an expert in the
// decode pass then returns an error to the request instead of ending the server. The iterations that follow a failure
// are skipped (failed()), the others have finished by the end of the region. Use: declare one OmpErrors before the
// region, wrap the body of every iteration in run(), call rethrow() after the region.
#pragma once

#include <atomic>
#include <exception>
#include <utility>

namespace tona::backend {

class OmpErrors {
public:
    template <class F>
    void run(F&& body) noexcept {
        if (state_.load(std::memory_order_relaxed) != kNone) return;
        try {
            std::forward<F>(body)();
        } catch (...) {
            int expected = kNone;
            // the thread that wins the flag stores its exception and then publishes it (release); later ones are
            // dropped. The publishing store is what rethrow() reads (acquire), so the exception_ptr is ordered by this
            // code and not by the join of the OpenMP threads, which a thread sanitizer cannot see.
            if (state_.compare_exchange_strong(expected, kStoring, std::memory_order_relaxed)) {
                error_ = std::current_exception();
                state_.store(kStored, std::memory_order_release);
            }
        }
    }
    bool failed() const { return state_.load(std::memory_order_acquire) != kNone; }
    // After the region (every thread is done): raise the first exception, if any
    void rethrow() const {
        if (state_.load(std::memory_order_acquire) == kStored) std::rethrow_exception(error_);
    }

private:
    static constexpr int kNone = 0, kStoring = 1, kStored = 2;
    std::atomic<int> state_{kNone};
    std::exception_ptr error_;
};

}  // namespace tona::backend
