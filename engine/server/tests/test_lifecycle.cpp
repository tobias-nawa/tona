// Unit tests for ModelLifecycle (server/lifecycle.h): on-demand load, idle unload, idle exit, and concurrency races.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "server/lifecycle.h"

using namespace tona::server;
using Ms = std::chrono::milliseconds;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("failed: %s\n", what);
        fails++;
    }
}

template <class Pred>
bool wait_for(Pred&& pred, Ms limit = Ms(2000)) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!pred()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(Ms(5));
    }
    return true;
}

// Gate for deterministic synchronization inside load/unload callbacks without timing races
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

void test_on_demand_load_and_idle_unload() {
    std::atomic<int> loads{0}, unloads{0};
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    cfg.idle_unload = Ms(40);
    ModelLifecycle lc(cfg, [&] { loads++; }, [&] { unloads++; });

    check(lc.state() == ModelState::Unloaded, "starts unloaded");
    check(!lc.try_lease(), "try_lease fails while unloaded");

    {
        auto got = lc.acquire_lease();
        check(static_cast<bool>(got), "first acquire loads on demand");
        check(loads == 1 && unloads == 0, "loaded once");
        // Holding the lease must prevent idle unload even past idle_unload
        std::this_thread::sleep_for(Ms(80));
        check(unloads == 0 && lc.state() == ModelState::Loaded, "lease blocks idle unload");
    }

    check(wait_for([&] { return unloads == 1 && lc.state() == ModelState::Unloaded; }), "idle unload fires");
    auto again = lc.acquire_lease();
    check(static_cast<bool>(again) && loads == 2, "second request reloads");
}

void test_idle_exit_after_unload() {
    std::atomic<int> loads{0}, unloads{0}, exits{0};
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    cfg.idle_unload = Ms(30);
    cfg.idle_exit = Ms(0);
    ModelLifecycle lc(cfg, [&] { loads++; }, [&] { unloads++; }, [&] { exits++; });

    // idle_exit=0 with lazy_load waits for a load+unload cycle before exiting
    std::this_thread::sleep_for(Ms(40));
    check(exits == 0 && lc.state() == ModelState::Unloaded, "lazy_load + idle_exit=0 waits for first use");

    {
        auto got = lc.acquire_lease();
        check(static_cast<bool>(got), "acquire before idle exit");
    }
    check(wait_for([&] { return exits == 1 && lc.state() == ModelState::Exiting; }), "exits right after unload");
    check(loads == 1 && unloads == 1, "one load and one unload before exit");
    auto late = lc.acquire_lease();
    check(!late && late.state == ModelState::Exiting, "post-exit acquire rejected");
}

void test_idle_exit_grace_window() {
    std::atomic<int> exits{0};
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    cfg.idle_exit = Ms(60);
    ModelLifecycle lc(cfg, [] {}, [] {}, [&] { exits++; });

    check(wait_for([&] { return exits == 1 && lc.state() == ModelState::Exiting; }), "idle exit after grace window");
}

void test_concurrent_requests_single_load() {
    Gate gate;
    std::atomic<int> loads{0}, ok{0};
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    ModelLifecycle lc(
        cfg,
        [&] {
            loads++;
            gate.enter_and_wait();
        },
        [] {});

    constexpr int kThreads = 6;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int i = 0; i < kThreads; i++) {
        threads.emplace_back([&] {
            auto got = lc.acquire_lease(true, true);
            if (got) ok++;
        });
    }
    gate.wait_entered();
    auto nonblocking = lc.acquire_lease(true, false);
    check(!nonblocking && nonblocking.state == ModelState::Loading, "non-blocking acquire reports Loading");
    gate.release();
    for (auto& t : threads) t.join();

    check(loads == 1, "concurrent requests trigger only one load");
    check(ok == kThreads, "all concurrent waiters succeed");
}

void test_request_during_unload_reloads() {
    Gate unload_gate;
    std::atomic<int> loads{0}, unloads{0}, overlap{0}, active_ops{0};
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    ModelLifecycle lc(
        cfg,
        [&] {
            if (active_ops.fetch_add(1) != 0) overlap++;
            loads++;
            active_ops.fetch_sub(1);
        },
        [&] {
            if (active_ops.fetch_add(1) != 0) overlap++;
            unload_gate.enter_and_wait();
            unloads++;
            active_ops.fetch_sub(1);
        });

    check(lc.load_now().empty(), "initial load");
    std::thread unloader([&] { lc.request_unload(); });
    unload_gate.wait_entered();
    check(lc.state() == ModelState::Unloading, "in Unloading state");

    std::atomic<bool> got_lease{false};
    std::thread requester([&] {
        auto res = lc.acquire_lease(true, true);
        got_lease = static_cast<bool>(res);
    });
    std::this_thread::sleep_for(Ms(20));
    check(!got_lease, "requester waits while unloading");
    unload_gate.release();

    unloader.join();
    requester.join();
    check(got_lease, "requester succeeds after reload");
    check(loads == 2 && unloads == 1 && overlap == 0, "unload and reload serialized cleanly");
}

void test_deferred_unload_while_busy() {
    std::atomic<int> unloads{0};
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    ModelLifecycle lc(cfg, [] {}, [&] { unloads++; });

    {
        auto lease = lc.acquire_lease();
        check(static_cast<bool>(lease), "lease acquired");
        check(!lc.request_unload(), "request_unload defers while lease is active");
        check(lc.snapshot().unload_pending && unloads == 0, "unload marked pending");
    }
    check(wait_for([&] { return unloads == 1 && lc.state() == ModelState::Unloaded; }), "deferred unload runs on idle");
}

void test_load_failure_shared_and_recoverable() {
    Gate gate;
    std::atomic<int> loads{0}, failed{0};
    std::atomic<bool> should_fail{true};
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    ModelLifecycle lc(
        cfg,
        [&] {
            loads++;
            if (should_fail) {
                gate.enter_and_wait();
                throw std::runtime_error("disk read failed");
            }
        },
        [] {});

    constexpr int kThreads = 3;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int i = 0; i < kThreads; i++) {
        threads.emplace_back([&] {
            auto res = lc.acquire_lease(true, true);
            if (!res && res.error == "disk read failed") failed++;
        });
    }
    gate.wait_entered();
    gate.release();
    for (auto& t : threads) t.join();

    check(loads == 1 && failed == kThreads, "all waiters observe single failed load");
    check(lc.state() == ModelState::Unloaded, "returns to Unloaded after load failure");

    should_fail = false;
    auto retry = lc.acquire_lease();
    check(static_cast<bool>(retry) && loads == 2, "subsequent load succeeds");
}

}  // namespace

int main() {
    test_on_demand_load_and_idle_unload();
    test_idle_exit_after_unload();
    test_idle_exit_grace_window();
    test_concurrent_requests_single_load();
    test_request_during_unload_reloads();
    test_deferred_unload_while_busy();
    test_load_failure_shared_and_recoverable();
    return fails ? 1 : 0;
}
