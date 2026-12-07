// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "cpu/team_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "base/env.h"
#include "cpu/wait_class.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace tona::cpu {

namespace {

// A spin loop that reads the clock every kPauses pauses and finds more than this between two reads lost its core
constexpr uint64_t kGapNs = 50'000;
constexpr int kPauses = 64;
// Inside a call every thread is running and the others arrive within microseconds: a short spin at the barriers,
// whatever the budget between the calls (parking at all three barriers of a call costs 3 futex round trips)
constexpr uint32_t kInCallSpinUs = 30;  // used by TeamPool::run_impl, kept here with its reason

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

void park(std::atomic<uint32_t>& a, uint32_t old) { a.wait(old, std::memory_order_seq_cst); }

}  // namespace

void wake_all(WaitFlag& f) { f.v.notify_all(); }

bool wait_change(WaitFlag& f, uint32_t old, uint32_t spin_us, TeamShared& shared) {
    if (f.v.load(std::memory_order_acquire) != old) return false;
    const uint32_t budget = spin_us;
    if (budget > 0) {
        uint64_t last = now_ns();
        const uint64_t end = last + static_cast<uint64_t>(budget) * 1000;
        for (;;) {
            bool changed = false;
            for (int i = 0; i < kPauses && !changed; ++i) {
                changed = f.v.load(std::memory_order_acquire) != old;
                if (!changed) cpu_relax();
            }
            // The clock is read before returning too: a thread that lost its core while it spun and wakes up to a
            // changed flag would otherwise never show the gap
            const uint64_t t = now_ns();
            if (t - last > kGapNs) shared.preempted.fetch_add(1, std::memory_order_relaxed);
            last = t;
            if (changed) return false;
            if (t >= end) break;
        }
    }
    // seq_cst on both sides: either the notifier sees the waiter and wakes it, or the waiter sees the new value
    f.waiters.fetch_add(1, std::memory_order_seq_cst);
    bool parked = false;
    while (f.v.load(std::memory_order_seq_cst) == old) {
        park(f.v, old);
        parked = true;
    }
    f.waiters.fetch_sub(1, std::memory_order_seq_cst);
    return parked;
}

void barrier_arrive(TeamBarrier& b, int n, TeamShared& shared) {
    if (n <= 1) return;
    const uint32_t g = b.gen.v.load(std::memory_order_acquire);
    if (b.arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == static_cast<uint32_t>(n)) {
        b.arrived.store(0, std::memory_order_relaxed);
        b.gen.v.fetch_add(1, std::memory_order_seq_cst);
        if (b.gen.waiters.load(std::memory_order_seq_cst) > 0) wake_all(b.gen);
        return;
    }
    wait_change(b.gen, g,
                std::max(shared.incall_spin_us.load(std::memory_order_relaxed),
                         shared.budget_us.load(std::memory_order_relaxed)),
                shared);
}

TeamPool& TeamPool::instance() {
    static TeamPool p;
    return p;
}

// TONA_CPU_WAIT=passive|spin|adaptive forces a mode (measurement override); otherwise the class table decides
TeamPool::TeamPool() {
    const char* forced = env::text("TONA_CPU_WAIT");
    class_ok_ = adaptive_wait_allowed(detect_cpu_id(), false);
    if (forced) {
        const std::string m = forced;
        mode_ = m == "passive" ? 1 : m == "spin" ? 2 : 0;
        class_ok_ = mode_ != 1;
        pure_passive_ = mode_ == 1;
    } else {
        mode_ = class_ok_ ? 0 : 1;
    }
    if (env::integer("TONA_CPU_WAIT_CAP", 0) > 0)
        params_.cap_us = static_cast<uint32_t>(env::integer("TONA_CPU_WAIT_CAP", 0));
    ctrl_ = WaitController(params_);
    shared_.budget_us.store(mode_ == 2 ? params_.cap_us : 0, std::memory_order_relaxed);
    shared_.incall_spin_us.store(mode_ == 2 ? kInCallSpinUs : 0, std::memory_order_relaxed);
    const WaitClass* cls = find_wait_class(detect_cpu_id());
    std::fprintf(stderr, "cpu experts: wait %s%s%s\n",
                 mode_ == 0   ? "adaptive"
                 : mode_ == 2 ? "spin"
                              : "passive",
                 cls ? ", class " : ", no measured class", cls ? cls->name : "");
}

// On battery the pool parks (spinning costs power); looked at every 2 s, a file read per power supply
void TeamPool::check_power(uint64_t now) {
    if (mode_ != 0 || now < next_power_ns_) return;
    next_power_ns_ = now + 2'000'000'000ull;
    const bool battery = on_battery();
    if (battery == on_battery_) return;
    on_battery_ = battery;
    ctrl_ = WaitController(params_);
    shared_.budget_us.store(0, std::memory_order_relaxed);
}

void TeamPool::force_mode(WaitMode m) {
    std::lock_guard<std::mutex> lk(mu_);
    frozen_ = m != WaitMode::Adaptive;
    if (m == WaitMode::Adaptive) ctrl_ = WaitController(params_);
    shared_.budget_us.store(m == WaitMode::Spin ? params_.cap_us : 0, std::memory_order_relaxed);
    shared_.incall_spin_us.store(m == WaitMode::Spin ? kInCallSpinUs : 0, std::memory_order_relaxed);
}

TeamPool::~TeamPool() {
    stop_.store(true, std::memory_order_seq_cst);
    go_.v.fetch_add(1u << 8, std::memory_order_seq_cst);
    wake_all(go_);
    for (auto& t : threads_) t.join();
}

void TeamPool::grow(int workers) {
    while (static_cast<int>(threads_.size()) < workers) {
        const int tid = static_cast<int>(threads_.size()) + 1;
        // The word as it is now: the worker waits for the next call, not for one that came before it existed
        const uint32_t seen = go_.v.load(std::memory_order_acquire);
        threads_.emplace_back([this, tid, seen] { worker_main(tid, seen); });
    }
}

void TeamPool::worker_main(int tid, uint32_t seen) {
    for (;;) {
        const bool parked = wait_change(go_, seen, shared_.budget_us.load(std::memory_order_relaxed), shared_);
        seen = go_.v.load(std::memory_order_acquire);
        if (stop_.load(std::memory_order_acquire)) return;
        // Not in this call's team: the master does not wait for this worker
        if (tid >= static_cast<int>(seen & 0xffu)) continue;
        if (parked) {
            const uint64_t lat = (now_ns() - shared_.t_publish_ns) / 1000;
            uint32_t cur = shared_.wake_us.load(std::memory_order_relaxed);
            const uint32_t v = static_cast<uint32_t>(lat > 0xffffffffu ? 0xffffffffu : lat);
            while (v > cur && !shared_.wake_us.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
            }
        }
        Team t(tid, shared_);
        fn_(ctx_, t);
        barrier_arrive(shared_.join, shared_.n, shared_);
    }
}

void TeamPool::run_impl(int n, void* ctx, Fn fn) {
    std::lock_guard<std::mutex> lk(mu_);
    if (n <= 1) {
        shared_.n = 1;
        Team t(0, shared_);
        fn(ctx, t);
        return;
    }
    n = std::min(n, 255);  // the team size shares a word with the generation
    grow(n - 1);
    shared_.n = n;
    ctx_ = ctx;
    fn_ = fn;
    for (auto& l : shared_.loop) l.store(0, std::memory_order_relaxed);
    shared_.preempted.store(0, std::memory_order_relaxed);
    shared_.wake_us.store(0, std::memory_order_relaxed);
    shared_.t_publish_ns = now_ns();
    check_power(shared_.t_publish_ns);
    gen_ += 1u << 8;
    go_.v.store(gen_ | static_cast<uint32_t>(n), std::memory_order_seq_cst);
    if (go_.waiters.load(std::memory_order_seq_cst) > 0) wake_all(go_);
    Team t0(0, shared_);
    fn(ctx, t0);
    barrier_arrive(shared_.join, n, shared_);
    if (frozen_ || pure_passive_ || mode_ == 2) return;
    // The controller also runs for a parked class: its calm decides whether the barriers inside a call may spin (30 us,
    // which saves three futex round trips); under load they park at once like the passive wait
    const uint32_t b = ctrl_.on_call(
        {shared_.preempted.load(std::memory_order_relaxed), shared_.wake_us.load(std::memory_order_relaxed)});
    shared_.incall_spin_us.store(ctrl_.calm_now() ? kInCallSpinUs : 0, std::memory_order_relaxed);
    if (mode_ == 0 && !on_battery_) shared_.budget_us.store(b, std::memory_order_relaxed);
}

}  // namespace tona::cpu
