// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How the host waits for the megakernel's message: the time budget while it polls the mailbox (#1424) and the test
// hooks that make the host late. Host only, no HIP.
#pragma once

#include <algorithm>
#include <chrono>
#include <thread>

#include "backends/hip/kernels/mega_invariants.h"
#include "base/env.h"

namespace tona::gpu {

// The kernel answers within its own limits: every wait of it ends in a message, a yield or an abort well inside the
// driver's 2 s limit. A kernel that says nothing for `limit` while the host polls is hung. Time the host did not poll
// is not charged: under heavy load the thread can stay off the CPU for seconds (112 s model loads were seen, #1424),
// and the kernel answers during that time. A pause between two polls counts as polling up to the kernel's own yield
// interval (a host that polls does not miss a yield); a longer one was a host that was not scheduled.
class PollBudget {
public:
    using Clock = std::chrono::steady_clock;

    PollBudget(Clock::time_point start, std::chrono::milliseconds limit, int32_t yield_ms)
        : start_(start), last_(start), limit_(limit), gap_(std::max<int32_t>(100, yield_ms)) {}

    // Call at intervals of a few milliseconds while polling; true when the kernel has been silent for `limit`
    bool spent(Clock::time_point now) {
        if (now - last_ > gap_) start_ += now - last_;
        last_ = now;
        return now - start_ > limit_;
    }

    // Progress seen (a message, a yield): the next wait starts from zero
    void restart(Clock::time_point now) { start_ = last_ = now; }

private:
    Clock::time_point start_, last_;
    std::chrono::milliseconds limit_, gap_;
};

// The budget is spent: before the kernel is called silent, look once more. A message, a yield or an abort of this pass
// has arrived while the host was away; then the budget starts again and the normal handling of it follows.
template <class Mailbox>  // MegaMailbox; a template so that this header needs no HIP
inline bool kernel_silent(PollBudget& budget, bool message, const Mailbox& mb, uint64_t pass_seq, uint32_t stride) {
    const bool yielded = __atomic_load_n(&mb.yield_seq, __ATOMIC_ACQUIRE) == mega_yield_tag(pass_seq, stride);
    const bool aborted = __atomic_load_n(&mb.aborted, __ATOMIC_ACQUIRE) == mega_abort_tag(pass_seq, stride);
    if (!message && !yielded && !aborted) return true;
    budget.restart(PollBudget::Clock::now());
    return false;
}

// TONA_TEST_ROUTER_DELAY_MS=n: the host answers the router number TONA_TEST_ROUTER_DELAY_AT (1-based, counted over all
// routers it serves, default 1) n ms late, as a host under heavy load does. The kernel must pause at the step (yield)
// and go on when the answer is there; the tokens stay the same.
inline void test_router_delay() {
    static const int delay_ms = (int)env::integer("TONA_TEST_ROUTER_DELAY_MS", 0);
    if (delay_ms <= 0) return;
    static const int at = (int)env::integer("TONA_TEST_ROUTER_DELAY_AT", 1);
    static int served = 0;
    if (++served == at) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
}

// TONA_TEST_ROUTER_WAIT_STALL_MS=n: the host thread is off the CPU for n ms once, inside the wait for the message of
// router number TONA_TEST_ROUTER_WAIT_STALL_AT (1-based, default 1), as under heavy load. The kernel answers, and
// yields, meanwhile; the pass must go on.
inline void test_wait_stall(bool first_poll) {
    static const int stall_ms = (int)env::integer("TONA_TEST_ROUTER_WAIT_STALL_MS", 0);
    if (stall_ms <= 0 || !first_poll) return;
    static const int at = (int)env::integer("TONA_TEST_ROUTER_WAIT_STALL_AT", 1);
    static int waits = 0;
    if (++waits == at) std::this_thread::sleep_for(std::chrono::milliseconds(stall_ms));
}

}  // namespace tona::gpu
