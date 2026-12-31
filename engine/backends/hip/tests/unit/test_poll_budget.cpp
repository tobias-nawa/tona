// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The host's time budget for the kernel's message: time the host did not poll is not charged (#1424).
#include "backends/hip/platform/mega_poll.h"
#include "testing/test_support.h"

namespace {

using namespace tona::gpu;
using std::chrono::milliseconds;
using std::chrono::seconds;

constexpr PollBudget::Clock::time_point kStart{};

// Polls every 2 ms for `n` polls; returns the time of the last one
PollBudget::Clock::time_point poll_for(PollBudget& b, PollBudget::Clock::time_point t, int n, bool& spent) {
    for (int i = 0; i < n && !spent; i++) spent = b.spent(t += milliseconds(2));
    return t;
}

void test_silent_kernel_is_called_hung_after_the_limit() {
    PollBudget b(kStart, seconds(10), 100);
    bool spent = false;
    const auto t = poll_for(b, kStart, 4900, spent);  // 9.8 s of polling
    EXPECT(!spent);
    poll_for(b, t, 200, spent);
    EXPECT(spent);
}

void test_a_pause_of_the_host_is_not_charged() {
    PollBudget b(kStart, seconds(10), 100);
    bool spent = false;
    auto t = poll_for(b, kStart, 2500, spent);  // 5 s of polling
    t += seconds(30);                           // the thread was off the CPU
    EXPECT(!b.spent(t));                        // the pause is not 10 s of silence
    t = poll_for(b, t, 2000, spent);            // 4 s more: 9 s in all
    EXPECT(!spent);
    poll_for(b, t, 1000, spent);  // past 10 s of polling
    EXPECT(spent);
}

void test_restart_after_progress() {
    PollBudget b(kStart, seconds(10), 100);
    bool spent = false;
    auto t = poll_for(b, kStart, 5100, spent);  // 10.2 s
    EXPECT(spent);
    b.restart(t);
    EXPECT(!b.spent(t + milliseconds(2)));
}

}  // namespace

int main() {
    return tona::test::run("poll_budget", [] {
        test_silent_kernel_is_called_hung_after_the_limit();
        test_a_pause_of_the_host_is_not_charged();
        test_restart_after_progress();
    });
}
