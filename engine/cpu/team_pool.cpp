// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "cpu/team_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

#include "base/core_layout.h"
#include "base/env.h"
#include "base/runtime_env.h"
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
constexpr uint32_t kInCallSpinUs = 30;  // used by TeamPool::update_wait_budget, kept here with its reason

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

void record_wake_us(TeamShared& shared) {
    const uint64_t lat = (now_ns() - shared.t_publish_ns) / 1000;
    uint32_t cur = shared.wake_us.load(std::memory_order_relaxed);
    const uint32_t v = static_cast<uint32_t>(lat > 0xffffffffu ? 0xffffffffu : lat);
    while (v > cur && !shared.wake_us.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
    }
}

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

void TeamShared::capture_error(std::exception_ptr ep) {
    {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!err) err = std::move(ep);
    }
    failed.store(true, std::memory_order_seq_cst);
    // Wake any peers waiting at an intra-call Team::barrier() so they unwind to the join barrier.
    barrier.gen.v.fetch_add(1, std::memory_order_seq_cst);
    if (barrier.gen.waiters.load(std::memory_order_seq_cst) > 0) wake_all(barrier.gen);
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

void barrier_arrive_abortable(TeamBarrier& b, int n, TeamShared& shared) {
    if (shared.failed.load(std::memory_order_acquire)) throw TeamAbort{};
    if (n <= 1) return;
    const uint32_t g = b.gen.v.load(std::memory_order_acquire);
    if (shared.failed.load(std::memory_order_acquire)) throw TeamAbort{};
    if (b.arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == static_cast<uint32_t>(n)) {
        b.arrived.store(0, std::memory_order_relaxed);
        b.gen.v.fetch_add(1, std::memory_order_seq_cst);
        if (b.gen.waiters.load(std::memory_order_seq_cst) > 0) wake_all(b.gen);
        if (shared.failed.load(std::memory_order_acquire)) throw TeamAbort{};
        return;
    }
    wait_change(b.gen, g,
                std::max(shared.incall_spin_us.load(std::memory_order_relaxed),
                         shared.budget_us.load(std::memory_order_relaxed)),
                shared);
    if (shared.failed.load(std::memory_order_acquire)) throw TeamAbort{};
}

TeamPool& TeamPool::instance() {
    static TeamPool p;
    return p;
}

TeamPool& TeamPool::audio_instance() {
    static TeamPool p(core_layout::detect_performance_cores() > 0, StragglerParams{}, "cpu audio");
    return p;
}

std::unique_ptr<TeamPool> TeamPool::create_for_test(bool hybrid, StragglerParams straggler) {
    return std::unique_ptr<TeamPool>(new TeamPool(hybrid, straggler));
}

TeamPool::TeamPool() : TeamPool(core_layout::detect_performance_cores() > 0, StragglerParams{}, "cpu experts") {}

// TONA_CPU_WAIT=passive|spin|adaptive forces a mode (measurement override); otherwise the class table decides
TeamPool::TeamPool(bool hybrid, StragglerParams straggler, const char* label)
    : straggler_params_(straggler), hybrid_(hybrid) {
    for (auto& a : assign_) a.store(0, std::memory_order_relaxed);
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
    std::fprintf(stderr, "%s: wait %s%s%s\n", label,
                 mode_ == 0   ? "adaptive"
                 : mode_ == 2 ? "spin"
                              : "passive",
                 cls ? ", class " : ", no measured class", cls ? cls->name : "");
}

int TeamPool::excluded_count() const { return static_cast<int>(excluded_count_.load(std::memory_order_relaxed)); }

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
    park_.v.fetch_add(1u, std::memory_order_seq_cst);
    wake_all(park_);
    for (auto& t : threads_) t.join();
}

void TeamPool::invoke_body(void* ctx, Fn fn, Team& t) {
    try {
        fn(ctx, t);
    } catch (const TeamAbort&) {
        // Peer thread already captured the originating exception and woke barriers.
        return;
    } catch (...) {
        shared_.capture_error(std::current_exception());
    }
}

void TeamPool::park_inactive(uint32_t seen) {
    const uint32_t pv = park_.v.load(std::memory_order_seq_cst);
    park_.waiters.fetch_add(1, std::memory_order_seq_cst);
    while (park_.v.load(std::memory_order_seq_cst) == pv && go_.v.load(std::memory_order_seq_cst) == seen &&
           !stop_.load(std::memory_order_seq_cst)) {
        park(park_.v, pv);
    }
    park_.waiters.fetch_sub(1, std::memory_order_seq_cst);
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
    if (hybrid_) {
        worker_main_hybrid(tid, seen);
        return;
    }
    for (;;) {
        const bool parked = wait_change(go_, seen, shared_.budget_us.load(std::memory_order_relaxed), shared_);
        seen = go_.v.load(std::memory_order_acquire);
        if (stop_.load(std::memory_order_acquire)) return;
        // Not in this call's team: park on park_ so go_.waiters counts only active workers.
        if (tid >= static_cast<int>(seen & 0xffu)) {
            park_inactive(seen);
            continue;
        }
        if (parked) record_wake_us(shared_);
        Team t(tid, shared_);
        invoke_body(ctx_, fn_, t);
        barrier_arrive(shared_.join, shared_.n, shared_);
    }
}

void TeamPool::worker_main_hybrid(int tid, uint32_t seen) {
    for (;;) {
        const bool parked = wait_change(go_, seen, shared_.budget_us.load(std::memory_order_relaxed), shared_);
        seen = go_.v.load(std::memory_order_acquire);
        if (stop_.load(std::memory_order_acquire)) return;
        if (tid >= static_cast<int>(seen & 0xffu)) {
            park_inactive(seen);
            continue;
        }
        const uint64_t a = assign_[static_cast<size_t>(tid)].load(std::memory_order_relaxed);
        if (static_cast<uint32_t>(a >> 32) != (seen >> 8)) {
            park_inactive(seen);
            continue;
        }
        if (parked) record_wake_us(shared_);
        const int rank = static_cast<int>(a & 0xffffffffu);
        Team t(rank, shared_);
        invoke_body(ctx_, fn_, t);
        if (shared_.track_arrival) shared_.arrival[rank] = static_cast<int64_t>(now_ns());
        barrier_arrive(shared_.join, shared_.n, shared_);
    }
}

int TeamPool::assign_ranks(int requested_n, uint32_t gen_id) {
    rank_tid_[0] = 0;
    int active_n = 1;
    const uint64_t tag = static_cast<uint64_t>(gen_id) << 32;
    for (int tid = 1; tid < requested_n; ++tid) {
        if (excluded_[static_cast<size_t>(tid)]) {
            assign_[static_cast<size_t>(tid)].store(0, std::memory_order_relaxed);
            continue;
        }
        const int rank = active_n++;
        rank_tid_[static_cast<size_t>(rank)] = tid;
        assign_[static_cast<size_t>(tid)].store(tag | static_cast<uint32_t>(rank), std::memory_order_relaxed);
    }
    return active_n;
}

void TeamPool::watch_stragglers(int active_n) {
    // Not detector_.reprobe(): the detector is rebuilt when the team shrinks, so the pool counts the calls itself
    if (any_excluded_ && ++calls_excluded_ >= straggler_params_.reprobe_calls) {
        excluded_.fill(false);
        excluded_count_.store(0, std::memory_order_relaxed);
        any_excluded_ = false;
        reprobed_ = true;
        calls_excluded_ = 0;
        detector_members_ = 0;
        return;
    }
    if (!shared_.track_arrival || active_n < 2) return;
    if (detector_members_ != active_n) {
        detector_ = StragglerDetector(active_n, straggler_params_);
        active_.assign(static_cast<size_t>(active_n), true);
        detector_members_ = active_n;
    }
    const int rank = detector_.on_call(shared_.arrival, active_);
    if (rank <= 0) return;
    const size_t tid = static_cast<size_t>(rank_tid_[static_cast<size_t>(rank)]);
    if (!excluded_[tid]) {
        excluded_[tid] = true;
        excluded_count_.fetch_add(1, std::memory_order_relaxed);
    }
    any_excluded_ = true;
    calls_excluded_ = 0;
    std::fprintf(stderr, "cpu experts: member %d is a straggler, the team runs on %d threads\n", rank, active_n - 1);
}

void TeamPool::update_wait_budget() {
    if (frozen_ || pure_passive_ || mode_ == 2) return;
    // The controller also runs for a parked class: its calm decides whether the barriers inside a call may spin (30 us,
    // which saves three futex round trips); under load they park at once like the passive wait
    const uint32_t b = ctrl_.on_call(
        {shared_.preempted.load(std::memory_order_relaxed), shared_.wake_us.load(std::memory_order_relaxed)});
    shared_.incall_spin_us.store(ctrl_.calm_now() ? kInCallSpinUs : 0, std::memory_order_relaxed);
    if (mode_ == 0 && !on_battery_) shared_.budget_us.store(b, std::memory_order_relaxed);
}

void TeamPool::publish_and_wake(int n, bool wake_park) {
    shared_.preempted.store(0, std::memory_order_relaxed);
    shared_.wake_us.store(0, std::memory_order_relaxed);
    shared_.t_publish_ns = now_ns();
    check_power(shared_.t_publish_ns);
    go_.v.store(gen_ | static_cast<uint32_t>(n), std::memory_order_seq_cst);
    if (go_.waiters.load(std::memory_order_seq_cst) > 0) wake_all(go_);
    if (wake_park) {
        park_.v.fetch_add(1u, std::memory_order_seq_cst);
        if (park_.waiters.load(std::memory_order_seq_cst) > 0) wake_all(park_);
    }
}

void TeamPool::run_impl(int n, void* ctx, Fn fn) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& l : shared_.loop) l.store(0, std::memory_order_relaxed);
    shared_.failed.store(false, std::memory_order_relaxed);
    shared_.err = nullptr;
    shared_.barrier.arrived.store(0, std::memory_order_relaxed);
    if (n <= 1) {
        shared_.n = 1;
        Team t(0, shared_);
        fn(ctx, t);
        return;
    }
    n = std::min(n, kMaxTeam - 1);  // the team size shares a word with the generation (1..255)
    grow(n - 1);
    gen_ += 1u << 8;
    if (gen_ == 0) gen_ = 1u << 8;  // reserve 0 for excluded slots in assign_
    const int active_n = hybrid_ ? assign_ranks(n, gen_ >> 8) : n;
    shared_.n = active_n;
    shared_.track_arrival = hybrid_ && active_n >= 2;
    if (active_n <= 1) {
        Team t0(0, shared_);
        fn(ctx, t0);
        if (hybrid_) watch_stragglers(1);
        return;
    }
    const bool wake_park = (n > prev_n_) || reprobed_;
    prev_n_ = n;
    reprobed_ = false;
    ctx_ = ctx;
    fn_ = fn;
    publish_and_wake(n, wake_park);
    Team t0(0, shared_);
    invoke_body(ctx, fn, t0);
    if (shared_.track_arrival) shared_.arrival[0] = static_cast<int64_t>(now_ns());
    barrier_arrive(shared_.join, active_n, shared_);
    if (shared_.err) {
        std::exception_ptr ep = std::exchange(shared_.err, nullptr);
        shared_.barrier.arrived.store(0, std::memory_order_relaxed);
        shared_.failed.store(false, std::memory_order_relaxed);
        std::rethrow_exception(ep);
    }
    if (hybrid_) watch_stragglers(active_n);
    update_wait_budget();
}

int default_threads() {
    static const int n = [] {
        if (const char* s = env::text("OMP_NUM_THREADS")) {
            char* end = nullptr;
            const long v = std::strtol(s, &end, 10);
            if (end != s && v >= 1) return static_cast<int>(std::min<long>(v, kMaxTeam - 1));
        }
        return std::max(1, runtime_env::detect_physical_cores());
    }();
    return n;
}

}  // namespace tona::cpu
