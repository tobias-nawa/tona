// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A test gate: a worker thread blocks inside enter_and_wait() until the test thread calls release()
#pragma once

#include <condition_variable>
#include <mutex>

namespace tona::test {

struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    bool entered = false;
    bool open = false;

    void enter_and_wait() {
        std::unique_lock lk(mu);
        entered = true;
        cv.notify_all();
        cv.wait(lk, [&] { return open; });
    }
    void wait_entered() {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return entered; });
    }
    void release() {
        {
            std::lock_guard lk(mu);
            open = true;
        }
        cv.notify_all();
    }
};

}  // namespace tona::test
