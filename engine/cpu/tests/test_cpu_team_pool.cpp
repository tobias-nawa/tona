// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The team pool (cpu/team_pool.h): work-sharing loops, barriers, non-hybrid fast path, and hybrid straggler exclusion
// and reprobe. Real threads, wide bounds.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

#include "cpu/team_pool.h"
#include "testing/test_support.h"

namespace {

using tona::cpu::StragglerParams;
using tona::cpu::Team;
using tona::cpu::TeamPool;

void verify_loops(TeamPool& pool, int n) {
    constexpr int64_t kN = 1000;
    std::vector<std::atomic<int>> hit(kN), hit2(kN);
    for (auto& h : hit) h = 0;
    for (auto& h : hit2) h = 0;
    int64_t sum = 0;
    pool.run(n, [&](Team& t) {
        t.dynamic(kN, 3, [&](int64_t k) { hit[static_cast<size_t>(k)]++; });
        int64_t seen = 0;
        for (auto& h : hit) seen += h.load();
        if (t.tid() == 0) sum = seen;
        t.barrier();
        t.blocks(kN, [&](int64_t k) { hit2[static_cast<size_t>(k)]++; });
    });
    bool once = true;
    for (int64_t k = 0; k < kN; ++k) {
        once = once && hit[static_cast<size_t>(k)] == 1 && hit2[static_cast<size_t>(k)] == 1;
    }
    EXPECT(once);
    EXPECT(sum == kN);
}

void test_many_runs() {
    std::atomic<int64_t> total{0};
    for (int r = 0; r < 3000; ++r) {
        TeamPool::instance().run(4, [&](Team& t) {
            for (int b = 0; b < 4; ++b) {
                total.fetch_add(1, std::memory_order_relaxed);
                t.barrier();
            }
        });
    }
    EXPECT(total.load() == 3000LL * 4 * 4);
}

void test_force() {
    using Mode = TeamPool::WaitMode;
    TeamPool& p = TeamPool::instance();
    p.force_mode(Mode::Spin);
    EXPECT(p.spinning() && p.budget_us() > 0);
    for (int r = 0; r < 50; ++r) p.run(3, [](Team& t) { t.barrier(); });
    EXPECT(p.spinning());
    p.force_mode(Mode::Passive);
    EXPECT(!p.spinning() && p.budget_us() == 0);
    for (int r = 0; r < 600; ++r) p.run(3, [](Team& t) { t.barrier(); });
    EXPECT(!p.spinning());
    p.force_mode(Mode::Adaptive);
    EXPECT(!p.spinning());
}

void test_non_hybrid_fast_path() {
    auto pool = TeamPool::create_for_test(false);
    EXPECT(!pool->hybrid());
    EXPECT(pool->excluded_count() == 0);
    for (int n : {1, 2, 4, 3, 6, 2}) verify_loops(*pool, n);
    EXPECT(pool->excluded_count() == 0);
}

void drive_slow_worker(TeamPool& pool, int n, std::thread::id slow_id, int calls, bool stop_on_exclude) {
    for (int call = 0; call < calls; ++call) {
        if (stop_on_exclude && pool.excluded_count() > 0) return;
        std::atomic<int> fast_done{0};
        pool.run(n, [&](Team& t) {
            t.barrier();
            if (std::this_thread::get_id() != slow_id) {
                fast_done.fetch_add(1, std::memory_order_release);
                return;
            }
            // Wait until every fast thread has woken past t.barrier() before lagging, so oversubscribed CI runners
            // cannot wake fast threads after slow_id finishes sleeping.
            while (fast_done.load(std::memory_order_acquire) < t.size() - 1) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            // 3 ms is well above min_lag_ns (0.1 ms) so slow_id stays strictly last at the join barrier.
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        });
    }
}

void test_hybrid_straggler_exclusion_and_reprobe() {
    StragglerParams sp;
    sp.min_lag_ns = 100'000;
    sp.window = 16;
    sp.confirm = 8;
    sp.same_share = 0.75;
    sp.min_team = 4;
    sp.reprobe_calls = 32;

    auto pool = TeamPool::create_for_test(true, sp);
    EXPECT(pool->hybrid());

    std::thread::id slow_id;
    pool->run(5, [&](Team& t) {
        if (t.tid() == 2) slow_id = std::this_thread::get_id();
    });
    drive_slow_worker(*pool, 5, slow_id, sp.window * 4, true);
    EXPECT(pool->excluded_count() == 1);

    // While excluded: dense ranks 0..3, slow_id stays out, work-sharing loops still cover every iteration
    std::atomic<int> seen_mask{0};
    std::atomic<bool> slow_ran{false};
    int active_size = 0;
    pool->run(5, [&](Team& t) {
        if (std::this_thread::get_id() == slow_id) slow_ran.store(true);
        if (t.tid() == 0) active_size = t.size();
        seen_mask.fetch_or(1 << t.tid());
    });
    EXPECT(active_size == 4);
    EXPECT(seen_mask.load() == 0b1111);
    EXPECT(!slow_ran.load());
    verify_loops(*pool, 5);

    // min_team = 4: even if another worker lags now, team never shrinks below 4
    std::thread::id second_slow_id;
    pool->run(5, [&](Team& t) {
        if (t.tid() == 1) second_slow_id = std::this_thread::get_id();
    });
    drive_slow_worker(*pool, 5, second_slow_id, sp.window, false);
    EXPECT(pool->excluded_count() == 1);

    // After reprobe_calls total excluded calls, the excluded slot rejoins
    for (int call = 0; call < sp.reprobe_calls && pool->excluded_count() > 0; ++call) {
        pool->run(5, [](Team& t) { t.barrier(); });
    }
    EXPECT(pool->excluded_count() == 0);

    std::atomic<bool> slow_rejoined{false};
    int restored_size = 0;
    pool->run(5, [&](Team& t) {
        if (std::this_thread::get_id() == slow_id) slow_rejoined.store(true);
        if (t.tid() == 0) restored_size = t.size();
    });
    EXPECT(restored_size == 5);
    EXPECT(slow_rejoined.load());
    verify_loops(*pool, 5);
}

void test_hybrid_small_team_with_excluded_worker() {
    StragglerParams sp;
    sp.min_lag_ns = 100'000;
    sp.window = 16;
    sp.confirm = 8;
    sp.min_team = 2;
    sp.reprobe_calls = 8;

    auto pool = TeamPool::create_for_test(true, sp);
    std::thread::id worker1_id;
    pool->run(3, [&](Team& t) {
        if (t.tid() == 1) worker1_id = std::this_thread::get_id();
    });
    drive_slow_worker(*pool, 3, worker1_id, sp.window * 4, true);
    EXPECT(pool->excluded_count() == 1);

    // Calling run(2) when worker 1 is excluded collapses active_n to 1 without hanging, and still advances reprobe
    for (int call = 0; call < sp.reprobe_calls + 1; ++call) {
        int ran = 0;
        pool->run(2, [&](Team& t) {
            if (t.tid() == 0) ran = t.size();
        });
        EXPECT(ran >= 1);
    }
    EXPECT(pool->excluded_count() == 0);
}

void test_parallel_helpers() {
    EXPECT(tona::cpu::default_threads() >= 1);
    constexpr int64_t kN = 137;
    std::vector<int> a(static_cast<size_t>(kN), 0), b(static_cast<size_t>(kN), 0);
    tona::cpu::parallel_for(kN, [&](int64_t i) { a[static_cast<size_t>(i)] = static_cast<int>(i + 1); }, 4);
    tona::cpu::parallel_for_dynamic(kN, 5, [&](int64_t i) { b[static_cast<size_t>(i)] = static_cast<int>(i + 1); }, 4);
    for (int64_t i = 0; i < kN; ++i) {
        EXPECT(a[static_cast<size_t>(i)] == i + 1);
        EXPECT(b[static_cast<size_t>(i)] == i + 1);
    }
    // Single-thread dynamic loop after multi-thread run must reset shared loop counter
    int64_t sum = 0;
    TeamPool::instance().run(1, [&](Team& t) { t.dynamic(10, 3, [&](int64_t k) { sum += k; }); });
    EXPECT(sum == 45);
    // Edge cases: empty range and single element
    int hits = 0;
    tona::cpu::parallel_for(0, [&](int64_t) { hits++; }, 4);
    tona::cpu::parallel_for_dynamic(0, 4, [&](int64_t) { hits++; }, 4);
    tona::cpu::parallel_for(1, [&](int64_t) { hits++; }, 4);
    EXPECT(hits == 1);
}

void test_exception_propagation_and_loop_bounds() {
    auto pool = TeamPool::create_for_test(false);
    // Worker throws before a barrier: no deadlock, no std::terminate, caller receives the exception.
    bool caught_worker = false;
    try {
        pool->run(4, [](Team& t) {
            if (t.tid() == 2) throw std::runtime_error("worker boom");
            t.barrier();
        });
    } catch (const std::runtime_error& e) {
        caught_worker = std::string(e.what()) == "worker boom";
    }
    EXPECT(caught_worker);
    // Pool remains healthy after an exception.
    verify_loops(*pool, 4);

    // Thread 0 throws before a barrier: workers unwind cleanly to join.
    bool caught_master = false;
    try {
        pool->run(4, [](Team& t) {
            if (t.tid() == 0) throw std::runtime_error("master boom");
            t.barrier();
        });
    } catch (const std::runtime_error& e) {
        caught_master = std::string(e.what()) == "master boom";
    }
    EXPECT(caught_master);
    verify_loops(*pool, 4);

    // Exceeding kMaxLoops in Team::dynamic() throws std::out_of_range instead of corrupting adjacent memory.
    bool caught_oob = false;
    try {
        pool->run(3, [](Team& t) {
            for (int i = 0; i <= tona::cpu::kMaxLoops; ++i) {
                t.dynamic(8, 2, [](int64_t) {});
            }
        });
    } catch (const std::out_of_range&) {
        caught_oob = true;
    }
    EXPECT(caught_oob);
    verify_loops(*pool, 3);
}

void test_excess_worker_parking_and_audio_pool() {
    // Dedicated audio pool is independent of the main LLM expert pool.
    EXPECT(&TeamPool::audio_instance() != &TeamPool::instance());
    int audio_hits = 0;
    TeamPool::audio_instance().run(2, [&](Team& t) {
        t.blocks(16, [&](int64_t) {
            if (t.tid() == 0) audio_hits++;
        });
    });
    EXPECT(audio_hits == 8);

    // Excess workers (tid >= n) park on park_ so go_.waiters reflects only active workers.
    auto pool = TeamPool::create_for_test(false);
    pool->force_mode(TeamPool::WaitMode::Passive);
    pool->run(5, [](Team& t) { t.barrier(); });
    pool->run(2, [](Team& t) { t.barrier(); });
    for (int i = 0; i < 200 && pool->parked_waiters() < 3; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT(pool->parked_waiters() == 3);
    EXPECT(pool->go_waiters() <= 1);
    // Growing n back to 5 wakes all parked workers cleanly.
    verify_loops(*pool, 5);
}

}  // namespace

int main() {
    return tona::test::run("cpu_team_pool", [] {
        test_force();
        for (int n : {1, 2, 4, 3, 8, 2}) verify_loops(TeamPool::instance(), n);
        test_many_runs();
        test_parallel_helpers();
        test_non_hybrid_fast_path();
        test_hybrid_straggler_exclusion_and_reprobe();
        test_hybrid_small_team_with_excluded_worker();
        test_exception_propagation_and_loop_bounds();
        test_excess_worker_parking_and_audio_pool();
    });
}
