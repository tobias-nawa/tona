// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Multi-slot idle-exit unit tests for ModelLifecycle and group_idle_exit_wait.
#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/resource.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "server/lifecycle.h"

namespace tona::server::tests {

namespace {

using Ms = std::chrono::milliseconds;

// A spinning thread uses the whole window; an idle one at most a few scheduler ticks (15.6 ms on Windows), so half the
// window separates the two on every platform
constexpr Ms kSpinWindow{200};
constexpr double kSpinLimitMs = 0.5 * kSpinWindow.count();

double cpu_time_ms() {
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

template <class Pred>
bool wait_for(Pred&& pred, Ms limit = Ms(2000)) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!pred()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(Ms(5));
    }
    return true;
}

struct SlotGroup {
    std::mutex mu;
    std::vector<std::unique_ptr<ModelLifecycle>> slots;
    std::atomic<bool> exited{false};
    std::atomic<int> exits{0};

    ~SlotGroup() {
        for (const auto& lc : slots)
            if (lc) lc->shutdown();
        std::vector<std::unique_ptr<ModelLifecycle>> doomed;
        {
            std::lock_guard lk(mu);
            doomed.swap(slots);
        }
    }

    ModelLifecycle& add(LifecycleConfig cfg) {
        const auto idle = cfg.idle_exit;
        auto gate = [this, idle](ModelLifecycle::Clock::time_point now) {
            std::vector<IdleExitSnapshot> snaps;
            std::lock_guard lk(mu);
            snaps.reserve(slots.size());
            for (const auto& lc : slots)
                if (lc) snaps.push_back(lc->idle_exit_snapshot());
            return group_idle_exit_wait(snaps, idle, now);
        };
        auto on_exit = [this] {
            if (!exited.exchange(true, std::memory_order_acq_rel)) exits++;
        };
        auto lc = std::make_unique<ModelLifecycle>(cfg, [] {}, [] {}, std::move(on_exit), std::move(gate));
        std::lock_guard lk(mu);
        slots.push_back(std::move(lc));
        return *slots.back();
    }
};

void check(int& fails, bool ok, const char* what) {
    if (!ok) {
        std::printf("failed: %s\n", what);
        fails++;
    }
}

void test_grace_window_blocks_while_primary_loaded(int& fails) {
    SlotGroup g;
    LifecycleConfig primary_cfg;
    primary_cfg.idle_exit = Ms(50);
    LifecycleConfig secondary_cfg = primary_cfg;
    secondary_cfg.lazy_load = true;

    ModelLifecycle& primary = g.add(primary_cfg);
    check(fails, primary.load_now().empty(), "multi-slot grace: primary loads");
    ModelLifecycle& secondary = g.add(secondary_cfg);

    const double cpu0 = cpu_time_ms();
    std::this_thread::sleep_for(kSpinWindow);
    const double cpu_ms = cpu_time_ms() - cpu0;

    check(fails, g.exits == 0 && primary.state() == ModelState::Loaded && secondary.state() == ModelState::Unloaded,
          "multi-slot grace: unloaded secondary does not exit while primary is loaded");
    check(fails, cpu_ms < kSpinLimitMs, "multi-slot grace: deferred secondary does not busy-spin");

    const auto unload_at = ModelLifecycle::Clock::now();
    check(fails, primary.request_unload(), "multi-slot grace: primary unloads");
    check(fails, wait_for([&] { return g.exits == 1; }), "multi-slot grace: exits after primary grace window");
    const auto elapsed = std::chrono::duration_cast<Ms>(ModelLifecycle::Clock::now() - unload_at);
    check(fails, elapsed >= Ms(35), "multi-slot grace: waits for primary idle_exit after unload");
    std::this_thread::sleep_for(Ms(80));
    check(fails, g.exits == 1, "multi-slot grace: exit_fn runs at most once");
}

void test_zero_idle_exit_waits_for_all_slots(int& fails) {
    SlotGroup g;
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    cfg.idle_exit = Ms(0);

    ModelLifecycle& s1 = g.add(cfg);
    ModelLifecycle& s2 = g.add(cfg);
    check(fails, s1.load_now().empty() && s2.load_now().empty(), "multi-slot zero: both slots load");

    check(fails, s1.request_unload(), "multi-slot zero: slot 1 unloads");
    const double cpu0 = cpu_time_ms();
    std::this_thread::sleep_for(kSpinWindow);
    const double cpu_ms = cpu_time_ms() - cpu0;

    check(fails, g.exits == 0 && s2.state() == ModelState::Loaded,
          "multi-slot zero: slot 1 unload does not exit while slot 2 is loaded");
    check(fails, cpu_ms < kSpinLimitMs, "multi-slot zero: deferred slot 1 does not busy-spin");

    check(fails, s2.request_unload(), "multi-slot zero: slot 2 unloads");
    check(fails, wait_for([&] { return g.exits == 1; }, Ms(2000)),
          "multi-slot zero: exits immediately once last loaded slot unloads");
    std::this_thread::sleep_for(Ms(40));
    check(fails, g.exits == 1, "multi-slot zero: exit_fn runs at most once");
}

void test_lazy_all_unloaded_exits_once(int& fails) {
    SlotGroup g;
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    cfg.idle_exit = Ms(50);

    g.add(cfg);
    g.add(cfg);
    check(fails, wait_for([&] { return g.exits == 1; }, Ms(2000)), "multi-slot lazy: exits after grace window");
    std::this_thread::sleep_for(Ms(80));
    check(fails, g.exits == 1, "multi-slot lazy: exit_fn runs at most once");
}

}  // namespace

int run_multi_slot_idle_exit_tests() {
    int fails = 0;
    test_grace_window_blocks_while_primary_loaded(fails);
    test_zero_idle_exit_waits_for_all_slots(fails);
    test_lazy_all_unloaded_exits_once(fails);
    return fails;
}

}  // namespace tona::server::tests
