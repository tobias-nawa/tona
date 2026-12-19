// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for ModelLifecycle (server/lifecycle.h): on-demand load, idle unload, idle exit, and concurrency races.
#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/resource.h>
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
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
    std::atomic<int> started{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int i = 0; i < kThreads; i++) {
        threads.emplace_back([&] {
            started++;
            auto res = lc.acquire_lease(true, true);
            if (!res && res.error == "disk read failed") failed++;
        });
    }
    gate.wait_entered();
    wait_for([&] { return started == kThreads; });
    std::this_thread::sleep_for(Ms(20));
    gate.release();
    for (auto& t : threads) t.join();

    check(loads == 1 && failed == kThreads, "all waiters observe single failed load");
    check(lc.state() == ModelState::Unloaded, "returns to Unloaded after load failure");

    should_fail = false;
    auto retry = lc.acquire_lease();
    check(static_cast<bool>(retry) && loads == 2, "subsequent load succeeds");
}

void test_state_names_leases_and_edge_cases() {
    check(std::string(model_state_name(ModelState::Unloaded)) == "unloaded", "name unloaded");
    check(std::string(model_state_name(ModelState::Loading)) == "loading", "name loading");
    check(std::string(model_state_name(ModelState::Loaded)) == "loaded", "name loaded");
    check(std::string(model_state_name(ModelState::Unloading)) == "unloading", "name unloading");
    check(std::string(model_state_name(ModelState::Exiting)) == "exiting", "name exiting");
    check(std::string(model_state_name(static_cast<ModelState>(99))) == "unknown", "name unknown");

    LifecycleConfig off_cfg;
    ModelLifecycle off_lc(off_cfg, [] {}, [] {});
    check(!off_lc.on_demand_enabled(), "default config disables on-demand");

    LifecycleConfig cfg;
    cfg.lazy_load = true;
    std::atomic<bool> throw_int{true};
    ModelLifecycle lc(
        cfg,
        [&] {
            if (throw_int) throw 42;  // NOLINT(bugprone-std-exception-baseclass) tests catch(...) path
        },
        [] { throw std::runtime_error("best-effort unload error"); });
    check(lc.on_demand_enabled(), "lazy_load enables on-demand");
    check(lc.load_now() == "unknown load error", "non-std::exception load error captured");

    throw_int = false;
    check(lc.load_now().empty(), "load_now succeeds");
    auto l1 = lc.try_lease();
    check(static_cast<bool>(l1), "try_lease succeeds when loaded");
    ModelLifecycle::Lease l2(std::move(l1));
    check(static_cast<bool>(l2), "lease move ctor transfers ownership");
    ModelLifecycle::Lease l3;
    l3 = std::move(l2);
    check(static_cast<bool>(l3), "lease move assign transfers ownership");
    l3.release();
    check(!l3, "explicit release clears lease");

    // Concurrent request_unload while already Unloading waits and returns true
    Gate unload_gate;
    ModelLifecycle lc2(cfg, [] {}, [&] { unload_gate.enter_and_wait(); });
    check(lc2.load_now().empty(), "lc2 loaded");
    std::thread u1([&] { lc2.request_unload(); });
    unload_gate.wait_entered();
    std::atomic<bool> u2_ok{false};
    std::thread u2([&] { u2_ok = lc2.request_unload(); });
    std::this_thread::sleep_for(Ms(15));
    unload_gate.release();
    u1.join();
    u2.join();
    check(u2_ok && lc2.state() == ModelState::Unloaded, "second request_unload waits for unloading");

    lc2.shutdown();
    check(!lc2.load_now().empty(), "load_now fails after shutdown");
}

void test_schedule_unload_async_no_deadlock() {
    std::atomic<int> unloads{0};
    std::thread::id unload_tid;
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    ModelLifecycle lc(
        cfg, [] {},
        [&] {
            unload_tid = std::this_thread::get_id();
            unloads++;
        });

    // No-op while already Unloaded
    lc.schedule_unload();
    std::this_thread::sleep_for(Ms(20));
    check(unloads == 0 && lc.state() == ModelState::Unloaded, "schedule_unload no-op when unloaded");

    // When idle and Loaded, schedule_unload runs asynchronously on timer_th_ (never caller thread)
    check(lc.load_now().empty(), "load before schedule_unload");
    const std::thread::id caller_tid = std::this_thread::get_id();
    lc.schedule_unload();
    check(wait_for([&] { return unloads == 1 && lc.state() == ModelState::Unloaded; }), "schedule_unload unloads");
    check(unload_tid != caller_tid, "schedule_unload runs off caller thread");

    // When busy, schedule_unload defers until the active lease finishes
    {
        auto lease = lc.acquire_lease();
        check(static_cast<bool>(lease), "lease acquired before schedule_unload");
        lc.schedule_unload();
        std::this_thread::sleep_for(Ms(25));
        check(unloads == 1 && lc.state() == ModelState::Loaded, "schedule_unload waits for active lease");
    }
    check(wait_for([&] { return unloads == 2 && lc.state() == ModelState::Unloaded; }),
          "schedule_unload fires after lease release");
}

void test_drain_unload_and_shutdown_atomic() {
    // 1. Loaded with an active lease and blocked concurrent acquirers: never reloads after unload.
    Gate unload_gate;
    std::atomic<int> loads{0}, unloads{0}, got_after{0};
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    ModelLifecycle lc(
        cfg, [&] { loads++; },
        [&] {
            unload_gate.enter_and_wait();
            unloads++;
        });
    auto active = lc.acquire_lease();
    check(static_cast<bool>(active) && loads == 1, "initial lease acquired");

    std::thread stopper([&] { lc.drain_unload_and_shutdown(); });
    check(wait_for([&] { return lc.snapshot().unload_pending; }), "drain_unload_and_shutdown arms drain");
    std::vector<std::thread> waiters;
    waiters.reserve(4);
    for (int i = 0; i < 4; ++i) {
        waiters.emplace_back([&] {
            if (lc.acquire_lease(true, true)) got_after++;
        });
    }
    active.lease.release();
    unload_gate.wait_entered();
    unload_gate.release();
    stopper.join();
    for (auto& t : waiters) t.join();
    check(loads == 1 && unloads == 1 && got_after == 0 && lc.state() == ModelState::Exiting,
          "drain_unload_and_shutdown blocks reload during unload");

    // 2. Concurrent in-flight load: waits for load to complete, immediately unloads it, and rejects requester.
    Gate load_gate;
    std::atomic<int> loads2{0}, unloads2{0}, got2{0};
    ModelLifecycle lc2(
        cfg,
        [&] {
            loads2++;
            load_gate.enter_and_wait();
        },
        [&] { unloads2++; });
    std::thread loader([&] {
        if (lc2.acquire_lease(true, true)) got2++;
    });
    load_gate.wait_entered();
    std::thread stopper2([&] { lc2.drain_unload_and_shutdown(); });
    std::this_thread::sleep_for(Ms(15));
    load_gate.release();
    loader.join();
    stopper2.join();
    check(loads2 == 1 && unloads2 == 1 && got2 == 0 && lc2.state() == ModelState::Exiting,
          "drain_unload_and_shutdown unloads in-flight load before exiting");
}

double process_cpu_ms() {
#if defined(_WIN32)
    FILETIME create{}, exit_t{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &create, &exit_t, &kernel, &user)) return 0.0;
    const auto to_u64 = [](FILETIME ft) {
        return (static_cast<uint64_t>(ft.dwHighDateTime) << 32) | static_cast<uint64_t>(ft.dwLowDateTime);
    };
    return static_cast<double>(to_u64(kernel) + to_u64(user)) * 1e-4;
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    const double u = static_cast<double>(ru.ru_utime.tv_sec) * 1e3 + static_cast<double>(ru.ru_utime.tv_usec) * 1e-3;
    const double s = static_cast<double>(ru.ru_stime.tv_sec) * 1e3 + static_cast<double>(ru.ru_stime.tv_usec) * 1e-3;
    return u + s;
#endif
}

void test_swapped_out_idle_exit_does_not_spin() {
    std::atomic<int> loads{0}, unloads{0}, exits{0};
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    cfg.idle_exit = Ms(20);
    ModelLifecycle lc(cfg, [&] { loads++; }, [&] { unloads++; }, [&] { exits++; });

    check(lc.load_now().empty(), "swapped-out test initial load");
    check(lc.drain_and_unload(), "drain_and_unload unloads slot");
    check(loads == 1 && unloads == 1 && lc.state() == ModelState::Unloaded, "slot unloaded after swap out");

    // A spinning thread uses the whole 200 ms; an idle one at most a few scheduler ticks (15.6 ms on Windows)
    const double cpu0 = process_cpu_ms();
    std::this_thread::sleep_for(Ms(200));
    const double cpu_ms = process_cpu_ms() - cpu0;

    check(exits == 0 && lc.state() == ModelState::Unloaded, "swapped-out slot does not trigger idle_exit");
    check(cpu_ms < 100.0, "swapped-out slot does not busy-spin past idle_exit");
}

}  // namespace

namespace tona::server::tests {
int run_multi_slot_idle_exit_tests();
}  // namespace tona::server::tests

int main() {
    test_on_demand_load_and_idle_unload();
    test_idle_exit_after_unload();
    test_idle_exit_grace_window();
    test_concurrent_requests_single_load();
    test_request_during_unload_reloads();
    test_deferred_unload_while_busy();
    test_load_failure_shared_and_recoverable();
    test_state_names_leases_and_edge_cases();
    test_schedule_unload_async_no_deadlock();
    test_drain_unload_and_shutdown_atomic();
    test_swapped_out_idle_exit_does_not_spin();
    fails += tona::server::tests::run_multi_slot_idle_exit_tests();
    return fails ? 1 : 0;
}
