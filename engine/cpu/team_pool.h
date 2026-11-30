// A persistent team of threads for the CPU experts: the calling thread is worker 0, the others wait between calls,
// spin for the budget of the WaitController (cpu/wait_budget.h) and then park (std::atomic::wait: futex, WaitOnAddress,
// __ulock). Replaces the OpenMP region of experts_ffn_fix, whose wait policy (passive or spinning) is fixed when the
// process starts.
#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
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

constexpr int kMaxTeam = 256;
constexpr int kMaxLoops = 8;  // work-sharing loops in one run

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
    alignas(64) std::atomic<int64_t> loop[kMaxLoops];
    TeamShared() {
        for (auto& l : loop) l.store(0, std::memory_order_relaxed);
    }
};

// Waits until f.v differs from old, spinning for spin_us first; true when the thread parked. Counts the spin gaps into
// shared.preempted.
bool wait_change(WaitFlag& f, uint32_t old, uint32_t spin_us, TeamShared& shared);
void wake_all(WaitFlag& f);
void barrier_arrive(TeamBarrier& b, int n, TeamShared& shared);

// What a body sees: its place in the team and the work-sharing loops (each ends in a barrier, like omp for)
class Team {
public:
    Team(int tid, TeamShared& sh) : tid_(tid), sh_(sh) {}
    int tid() const { return tid_; }
    int size() const { return sh_.n; }
    void barrier() { barrier_arrive(sh_.barrier, sh_.n, sh_); }

    // schedule(dynamic, chunk): the threads take chunks of the iterations [0, n) in turn
    template <class F>
    void dynamic(int64_t n, int64_t chunk, F&& f) {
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

    // Calibration probes: Spin and Passive set the budget at once (the cap or 0) and freeze the controller; Adaptive
    // gives it back, restarted from parked.
    enum class WaitMode { Spin, Passive, Adaptive };
    void force_mode(WaitMode m);

private:
    TeamPool();
    using Fn = void (*)(void*, Team&);
    void run_impl(int n, void* ctx, Fn fn);
    void grow(int workers);
    void worker_main(int tid);
    void check_power(uint64_t now);

    struct Slot {
        WaitFlag go;
        int rank = 0;  // place in the team of the current call, written before go is raised
    };
    int assign_ranks(int n);
    void watch_stragglers(int n);
    std::mutex mu_;
    TeamShared shared_;
    WaitParams params_;
    WaitController ctrl_;
    bool class_ok_ = false;
    bool on_battery_ = false;
    bool pure_passive_ = false;  // TONA_CPU_WAIT=passive: no spin anywhere (measurement override)
    bool frozen_ = false;        // force_mode(Spin or Passive): the controller leaves the budget alone
    uint64_t next_power_ns_ = 0;
    bool hybrid_ = false;         // the CPU has performance and efficiency cores: stragglers are watched
    std::vector<bool> excluded_;  // per worker slot: left out of the team as a straggler
    std::vector<int> rank_slot_;  // team rank -> slot index (rank 0 is the caller)
    std::vector<bool> active_;
    bool any_excluded_ = false;
    int calls_excluded_ = 0;
    StragglerDetector detector_{1};
    int detector_members_ = 0;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::vector<std::thread> threads_;
    void* ctx_ = nullptr;
    Fn fn_ = nullptr;
    std::atomic<bool> stop_{false};
    int mode_ = 0;  // 0 adaptive, 1 passive, 2 spin (TONA_CPU_WAIT, measurement override)
};

}  // namespace tona::cpu
