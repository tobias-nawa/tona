// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A persistent team of threads for the CPU experts: the calling thread is worker 0, the others wait between calls,
// spin for the budget of the WaitController (cpu/wait_budget.h) and then park (std::atomic::wait: futex, WaitOnAddress,
// __ulock). Replaces the OpenMP region of experts_ffn_fix, whose wait policy (passive or spinning) is fixed when the
// process starts.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "cpu/straggler.h"
#include "cpu/wait_budget.h"

namespace tona::cpu {

// A word that threads wait on: spin for a budget, then park. waiters lets the notifier skip the wake when nobody
// parked.
struct alignas(64) WaitFlag {
    std::atomic<uint32_t> v{0};
    std::atomic<uint32_t> waiters{0};
};

struct alignas(64) TeamBarrier {
    std::atomic<uint32_t> arrived{0};
    WaitFlag gen;
};

constexpr int kMaxTeam = 256;  // team size fits in the low 8 bits of go_.v (1..255)
constexpr int kMaxLoops = 8;   // work-sharing loops in one run

struct TeamShared {
    int n = 1;
    std::atomic<uint32_t> budget_us{0};
    std::atomic<uint32_t> incall_spin_us{0};  // spin at the barriers inside a call
    std::atomic<int> preempted{0};
    std::atomic<uint32_t> wake_us{0};
    uint64_t t_publish_ns = 0;
    bool track_arrival = false;  // hybrid CPU: members stamp their arrival at the join barrier
    int64_t arrival[kMaxTeam] = {};
    TeamBarrier barrier, join;
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::exception_ptr err;
    alignas(64) std::atomic<int64_t> loop[kMaxLoops];
    TeamShared() {
        for (auto& l : loop) l.store(0, std::memory_order_relaxed);
    }
    void capture_error(std::exception_ptr ep);
};

// Internal sentinel thrown from Team::barrier() when another team member threw an exception, so waiting threads
// unwind cleanly to the join barrier without deadlocking.
struct TeamAbort final : std::exception {
    const char* what() const noexcept override { return "team aborted"; }
};

// Waits until f.v differs from old, spinning for spin_us first; true when the thread parked. Counts the spin gaps into
// shared.preempted.
bool wait_change(WaitFlag& f, uint32_t old, uint32_t spin_us, TeamShared& shared);
void wake_all(WaitFlag& f);
void barrier_arrive(TeamBarrier& b, int n, TeamShared& shared);
void barrier_arrive_abortable(TeamBarrier& b, int n, TeamShared& shared);

// What a body sees: its place in the team and the work-sharing loops (each ends in a barrier, like omp for)
class Team {
public:
    Team(int tid, TeamShared& sh) : tid_(tid), sh_(sh) {}
    int tid() const { return tid_; }
    int size() const { return sh_.n; }
    void barrier() { barrier_arrive_abortable(sh_.barrier, sh_.n, sh_); }

    // schedule(dynamic, chunk): the threads take chunks of the iterations [0, n) in turn
    template <class F>
    void dynamic(int64_t n, int64_t chunk, F&& f) {
        if (loop_ >= kMaxLoops) throw std::out_of_range("Team::dynamic: exceeded kMaxLoops");
        std::atomic<int64_t>& next = sh_.loop[loop_++];
        for (;;) {
            const int64_t b = next.fetch_add(chunk, std::memory_order_relaxed);
            if (b >= n) break;
            const int64_t e = b + chunk < n ? b + chunk : n;
            for (int64_t k = b; k < e; ++k) f(k);
        }
        barrier();
    }
    // schedule(static): one contiguous block per thread
    template <class F>
    void blocks(int64_t n, F&& f) {
        const int64_t per = (n + sh_.n - 1) / sh_.n;
        const int64_t b = tid_ * per, e = b + per < n ? b + per : n;
        for (int64_t k = b; k < e; ++k) f(k);
        barrier();
    }

private:
    int tid_;
    int loop_ = 0;
    TeamShared& sh_;
};

class TeamPool {
public:
    static TeamPool& instance();
    // Dedicated pool for native audio ops so concurrent transcription does not stall LLM CPU decode or poison its
    // WaitController.
    static TeamPool& audio_instance();
    // Isolated pool for unit tests (for example, exercising hybrid straggler exclusion on a uniform host)
    static std::unique_ptr<TeamPool> create_for_test(bool hybrid, StragglerParams straggler = {});
    ~TeamPool();
    TeamPool(const TeamPool&) = delete;
    TeamPool& operator=(const TeamPool&) = delete;

    // body(Team&) runs on n threads (the caller is thread 0) and returns when all are done. One run at a time.
    template <class F>
    void run(int n, F&& body) {
        run_impl(n, &body, [](void* ctx, Team& t) { (*static_cast<F*>(ctx))(t); });
    }
    uint32_t budget_us() const { return shared_.budget_us.load(std::memory_order_relaxed); }
    // What a call costs right now: spinning (the threads spin through the gap between calls) or parked. A relaxed load,
    // cheap enough for a cost model that prices the CPU per layer.
    bool spinning() const { return budget_us() > 0; }
    bool hybrid() const { return hybrid_; }
    int excluded_count() const;
    uint32_t parked_waiters() const { return park_.waiters.load(std::memory_order_relaxed); }
    uint32_t go_waiters() const { return go_.waiters.load(std::memory_order_relaxed); }

    // Calibration probes: Spin and Passive set the budget at once (the cap or 0) and freeze the controller; Adaptive
    // gives it back, restarted from parked.
    enum class WaitMode { Spin, Passive, Adaptive };
    void force_mode(WaitMode m);

private:
    TeamPool();
    TeamPool(bool hybrid, StragglerParams straggler, const char* label = "cpu experts");
    using Fn = void (*)(void*, Team&);
    void run_impl(int n, void* ctx, Fn fn);
    void publish_and_wake(int n, bool wake_park);
    void invoke_body(void* ctx, Fn fn, Team& t);
    void park_inactive(uint32_t seen);
    void grow(int workers);
    void worker_main(int tid, uint32_t seen);
    void worker_main_hybrid(int tid, uint32_t seen);
    int assign_ranks(int requested_n, uint32_t gen_id);
    void watch_stragglers(int active_n);
    void update_wait_budget();
    void check_power(uint64_t now);

    // The call a worker waits for: generation in the upper 24 bits, requested team size in the lower 8. One word for
    // all workers, so a parked team is woken by a single futex call instead of one per worker, and on uniform CPUs a
    // worker knows from the word alone whether the call is its own.
    WaitFlag go_;
    // Separate parking word for excess (tid >= n) and excluded workers so go_.waiters reflects only active workers.
    WaitFlag park_;
    TeamShared shared_;
    uint64_t next_power_ns_ = 0;
    void* ctx_ = nullptr;
    Fn fn_ = nullptr;
    std::vector<std::thread> threads_;
    StragglerParams straggler_params_;
    std::mutex mu_;
    std::vector<bool> active_;
    StragglerDetector detector_{1};
    // Per worker slot (indexed by worker tid): upper 32 bits = gen_id, lower 32 bits = active rank; 0 when excluded.
    // Touched only when hybrid_ is true; uniform CPUs never read or write this array.
    std::array<std::atomic<uint64_t>, kMaxTeam> assign_{};
    uint32_t gen_ = 0;
    int prev_n_ = 0;
    int calls_excluded_ = 0;
    int detector_members_ = 0;
    int mode_ = 0;  // 0 adaptive, 1 passive, 2 spin (TONA_CPU_WAIT, measurement override)
    WaitParams params_;
    WaitController ctrl_;
    std::array<int, kMaxTeam> rank_tid_{};
    bool class_ok_ = false;
    bool on_battery_ = false;
    bool pure_passive_ = false;  // TONA_CPU_WAIT=passive: no spin anywhere (measurement override)
    bool frozen_ = false;        // force_mode(Spin or Passive): the controller leaves the budget alone
    const bool hybrid_ = false;  // hybrid P/E CPU: stragglers are watched and excluded
    bool any_excluded_ = false;
    bool reprobed_ = false;
    std::atomic<bool> stop_{false};
    std::atomic<size_t> excluded_count_{0};
    std::array<bool, kMaxTeam> excluded_{};
};

// Thread count for CPU parallel loops: OMP_NUM_THREADS when set to a positive integer, otherwise physical cores.
int default_threads();

// Static block-partitioned parallel loop over [0, n) using one contiguous slice per worker.
template <class F>
void parallel_for(int64_t n, F&& f, int threads = 0) {
    if (n <= 0) return;
    const int req = threads > 0 ? threads : default_threads();
    const int nt = static_cast<int>(std::min<int64_t>(req, n));
    if (nt <= 1) {
        for (int64_t i = 0; i < n; ++i) f(i);
        return;
    }
    TeamPool::instance().run(nt, [&](Team& team) { team.blocks(n, f); });
}

// Dynamic chunked parallel loop over [0, n) taking chunks of size chunk per worker.
template <class F>
void parallel_for_dynamic(int64_t n, int64_t chunk, F&& f, int threads = 0) {
    if (n <= 0) return;
    const int64_t step = chunk > 0 ? chunk : 1;
    const int req = threads > 0 ? threads : default_threads();
    const int nt = static_cast<int>(std::min<int64_t>(req, (n + step - 1) / step));
    if (nt <= 1) {
        for (int64_t i = 0; i < n; ++i) f(i);
        return;
    }
    TeamPool::instance().run(nt, [&](Team& team) { team.dynamic(n, step, f); });
}

}  // namespace tona::cpu
