// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for AdaptiveVramReserve (issue #180): priority floors, fast grow on desktop spikes, slow calm-gated
// decay, 8 GB vs 32 GB GPU caps, unified-memory pass-through, deterministic freeze, env overrides, and KvPool /
// VramGovernor integration.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

#include "core/memory/kv_pool.h"
#include "core/memory/priority.h"
#include "core/memory/vram_governor.h"
#include "core/memory/vram_monitor.h"
#include "core/memory/vram_reserve.h"
#include "testing/test_support.h"

namespace {

using namespace tona::backend;

constexpr int64_t MiB = 1ll << 20;
constexpr int64_t GiB = 1ll << 30;

struct EnvGuard {
    std::string key, old_val;
    bool had = false;
    EnvGuard(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) had = true, old_val = cur;
        if (v)
            tona::test::set_env(k, v);
        else
            tona::test::unset_env(k);
    }
    ~EnvGuard() {
        if (had)
            tona::test::set_env(key.c_str(), old_val.c_str());
        else
            tona::test::unset_env(key.c_str());
    }
};

void test_floors_across_priorities() {
    EnvGuard g_mb("TONA_VRAM_RESERVE_MB", nullptr);
    EnvGuard g_ad("TONA_VRAM_RESERVE_ADAPTIVE", nullptr);
    EnvGuard g_dt("TONA_DETERMINISTIC", nullptr);

    const Priority modes[] = {Priority::Work, Priority::Balanced, Priority::Tona};
    const int64_t floors[] = {2048 * MiB, 1024 * MiB, 768 * MiB};
    for (int i = 0; i < 3; ++i) {
        const auto cfg = VramReserveConfig::from_env(modes[i], 16 * GiB);
        EXPECT(cfg.floor_bytes == floors[i]);
        EXPECT(cfg.adaptive);
        AdaptiveVramReserve tr(cfg);
        EXPECT(tr.effective_reserve_bytes() == floors[i]);
        // Quiet desktop (0 and 300 MiB other) never drops below floor.
        EXPECT(tr.observe({16 * GiB, 16 * GiB, 0, 0.0}) == floors[i]);
        EXPECT(tr.observe({16 * GiB, 16 * GiB - 300 * MiB, 0, 10.0}) == floors[i]);
        EXPECT(tr.observe({16 * GiB, 16 * GiB, 0, 500.0}) == floors[i]);
    }
}

// The reserve is the headroom that stays free, not the use of the others: max(floor, margin of their use). A floor
// below the margin range shows the margin; with the default floor it is the floor.
void test_fast_grow_and_margin_bounds() {
    VramReserveConfig cfg;
    cfg.floor_bytes = 128 * MiB;
    cfg.total_vram_bytes = 16 * GiB;
    AdaptiveVramReserve tr(cfg);

    // Desktop holds 1500 MiB (tona holds 10 GiB): 15% margin = 225 MiB -> clamped to 256 MiB min.
    const int64_t tona = 10 * GiB;
    const int64_t free_1500 = 16 * GiB - tona - 1500 * MiB;
    const int64_t r1 = tr.observe({16 * GiB, free_1500, tona, 1.0});
    EXPECT(tr.observed_other_bytes() == 1500 * MiB);
    EXPECT(r1 == 256 * MiB);

    // Desktop spikes to 2400 MiB: 15% margin = 360 MiB (inside [256, 512]).
    const int64_t r2 = tr.observe({16 * GiB, 16 * GiB - tona - 2400 * MiB, tona, 2.0});
    EXPECT(r2 == 360 * MiB);

    // Desktop spikes to 4500 MiB: 15% margin = 675 MiB -> clamped to 512 MiB max.
    const int64_t r3 = tr.observe({16 * GiB, 16 * GiB - tona - 4500 * MiB, tona, 3.0});
    EXPECT(r3 == 512 * MiB);
    const VramReserveSnapshot snap = tr.snapshot();
    EXPECT(snap.floor_bytes == 128 * MiB && snap.observed_other_bytes == 4500 * MiB &&
           snap.peak_other_bytes == 4500 * MiB && snap.effective_reserve_bytes == r3 && snap.adaptive);
}

void test_slow_decay_and_no_thrashing() {
    VramReserveConfig cfg;
    cfg.floor_bytes = 128 * MiB;
    cfg.total_vram_bytes = 16 * GiB;
    AdaptiveVramReserve tr(cfg);

    // Spike to 3000 MiB: the margin is 450 MiB.
    const int64_t peak_r = tr.observe({16 * GiB, 16 * GiB - 3000 * MiB, 0, 0.0});
    EXPECT(peak_r == 450 * MiB);

    // Apps close (other = 400 MiB). Inside 60 s calm window, reserve must hold steady.
    EXPECT(tr.observe({16 * GiB, 16 * GiB - 400 * MiB, 0, 10.0}) == peak_r);
    // Minor compositor jitter (+40 MiB <= 64 MiB) does not reset the calm timer.
    EXPECT(tr.observe({16 * GiB, 16 * GiB - 440 * MiB, 0, 40.0}) == peak_r);
    // Medium transient spike (+300 MiB > 64 MiB) resets the calm timer so browser churn does not thrash.
    EXPECT(tr.observe({16 * GiB, 16 * GiB - 700 * MiB, 0, 55.0}) == peak_r);
    EXPECT(tr.observe({16 * GiB, 16 * GiB - 400 * MiB, 0, 65.0}) == peak_r);
    EXPECT(tr.observe({16 * GiB, 16 * GiB - 400 * MiB, 0, 110.0}) == peak_r);

    // After 60 s calm from t=55 (past t=115), decay starts slowly toward floor.
    const int64_t after_60 = tr.observe({16 * GiB, 16 * GiB - 400 * MiB, 0, 175.0});
    EXPECT(after_60 < peak_r && after_60 > 256 * MiB);

    // Long calm stretch decays smoothly to the margin of the 400 MiB still held (never below the floor) and decays
    // the peak after peak_window_s.
    double t = 175.0;
    for (int i = 0; i < 40; ++i) {
        t += 30.0;
        const int64_t r = tr.observe({16 * GiB, 16 * GiB - 400 * MiB, 0, t});
        EXPECT(r >= cfg.floor_bytes);
    }
    EXPECT(tr.effective_reserve_bytes() == 256 * MiB);
    EXPECT(tr.peak_other_bytes() < 3000 * MiB);
}

void test_small_8gb_vs_large_32gb_caps() {
    // 8 GB GPU: 5 GiB held by others leave 3 GiB free; the reserve is the floor, so Tona can use 2 GiB of it.
    VramReserveConfig cfg8;
    cfg8.floor_bytes = 1024 * MiB;
    cfg8.total_vram_bytes = 8 * GiB;
    AdaptiveVramReserve g8(cfg8);
    EXPECT(g8.observe({8 * GiB, 3 * GiB, 0, 0.0}) == 1024 * MiB);

    // Explicit user floor > 50% on 8 GB GPU is still respected (never drops below floor).
    VramReserveConfig cfg8_hi = cfg8;
    cfg8_hi.floor_bytes = 5 * GiB;
    AdaptiveVramReserve g8_hi(cfg8_hi);
    EXPECT(g8_hi.observe({8 * GiB, 2 * GiB, 0, 0.0}) == 5 * GiB);

    // 32 GB GPU: 6 GiB or 20 GiB held by others keep the floor; the half-card cap only binds a tiny floor/card.
    VramReserveConfig cfg32;
    cfg32.floor_bytes = 1024 * MiB;
    cfg32.total_vram_bytes = 32 * GiB;
    AdaptiveVramReserve g32(cfg32);
    EXPECT(g32.observe({32 * GiB, 26 * GiB, 0, 0.0}) == 1024 * MiB);
    EXPECT(g32.observe({32 * GiB, 12 * GiB, 0, 1.0}) == 1024 * MiB);
    VramReserveConfig tiny;
    tiny.floor_bytes = 64 * MiB;
    tiny.total_vram_bytes = 400 * MiB;
    EXPECT(startup_vram_reserve_bytes(tiny, 100 * MiB, 0) == 200 * MiB);  // margin 256 MiB, capped at half the card

    // Startup helper matches tracker on both 8 GB and 32 GB.
    EXPECT(startup_vram_reserve_bytes(cfg8, 3 * GiB, 0) == 1024 * MiB);
    EXPECT(startup_vram_reserve_bytes(cfg32, 26 * GiB, 0) == 1024 * MiB);
}

// What the reserve keeps free after the load on cards with other programs holding graphics memory (a browser with
// video, a call, an IDE). The free memory the engine sees already excludes what they hold, so the reserve is only the
// room for their growth: max(floor, 15 % of their use clamped to 256 to 512 MiB). With the default floor that is the
// floor for every use; a card with 9 GB held leaves Tona the rest. The situations are those of the planner matrix
// (engine/backends/cuda/tests/inkling/test_inkling_plan_matrix.cpp, #1630).
void test_reserve_on_cards_with_memory_held_by_others() {
    struct Case {
        int64_t card, held, floor, want_reserve;
    };
    const Case cases[] = {
        {8 * GiB, 512 * MiB, 1024 * MiB, 1024 * MiB}, {12 * GiB, 1536 * MiB, 1024 * MiB, 1024 * MiB},
        {12 * GiB, 3 * GiB, 1024 * MiB, 1024 * MiB},  {16 * GiB, 9 * GiB, 1024 * MiB, 1024 * MiB},
        {24 * GiB, 3 * GiB, 1024 * MiB, 1024 * MiB},  {8 * GiB, 6 * GiB, 1024 * MiB, 1024 * MiB},
        {12 * GiB, 512 * MiB, 128 * MiB, 256 * MiB},  {12 * GiB, 3 * GiB, 128 * MiB, 460 * MiB},
        {16 * GiB, 9 * GiB, 128 * MiB, 512 * MiB},
    };
    for (const Case& c : cases) {
        VramReserveConfig cfg;
        cfg.floor_bytes = c.floor;
        cfg.total_vram_bytes = c.card;
        const int64_t reserve = startup_vram_reserve_bytes(cfg, c.card - c.held, 0);
        EXPECT(reserve / MiB == c.want_reserve / MiB);
        EXPECT(reserve >= cfg.floor_bytes);  // never below the fixed minimum
    }
}

// The start and the monitors describe the same state: after a load that keeps the reserve free, the pressure monitor,
// the pool and the governor see no pressure while the other programs stay where they are, whatever they hold.
void test_start_and_monitors_agree() {
    for (const int64_t held : {1 * GiB, 3 * GiB, 9 * GiB}) {
        VramReserveConfig cfg;
        cfg.total_vram_bytes = 16 * GiB;
        const int64_t free_start = 16 * GiB - held;
        const int64_t reserve = startup_vram_reserve_bytes(cfg, free_start, 0);
        const int64_t tona = free_start - reserve;  // the plan uses everything but the reserve
        EXPECT(tona > 0 && reserve == cfg.floor_bytes);

        VramPressureMonitor mon(cfg);
        VramMarks marks;
        marks.reserve = reserve;
        VramGovernor gov(marks, 8, 2, 100);
        KvPool pool;
        pool.init(4, Priority::Balanced, reserve / MiB);
        for (int second = 0; second <= 600; ++second) {
            const double t = second;
            const int64_t free_now = 16 * GiB - held - tona;
            EXPECT(mon.sample(16 * GiB, free_now, tona, t));
            EXPECT(!mon.park_pending());
            EXPECT(mon.snapshot().effective_reserve_bytes == reserve);
            EXPECT(gov.sample(free_now, t, false) == 0);
            pool.set_vram_reserve_bytes(static_cast<size_t>(mon.snapshot().effective_reserve_bytes));
            EXPECT(pool.classify_vram(free_now) != PoolPressure::Short);
        }
    }
}

void test_unified_deterministic_and_env_overrides() {
    // Unified memory (Apple Silicon / integrated GPU) passes through at floor with adaptive=false.
    {
        EnvGuard g_mb("TONA_VRAM_RESERVE_MB", nullptr);
        EnvGuard g_ad("TONA_VRAM_RESERVE_ADAPTIVE", nullptr);
        EnvGuard g_dt("TONA_DETERMINISTIC", nullptr);
        const auto ucfg = VramReserveConfig::from_env(Priority::Balanced, 32 * GiB, true);
        EXPECT(!ucfg.adaptive && ucfg.unified && ucfg.floor_bytes == 1024 * MiB);
        AdaptiveVramReserve tr(ucfg);
        EXPECT(tr.observe({32 * GiB, 10 * GiB, 0, 0.0}) == 1024 * MiB);
        EXPECT(tr.observed_other_bytes() == 0 && !tr.adaptive());
    }
    // TONA_DETERMINISTIC=1 freezes effective reserve at floor regardless of desktop spikes.
    {
        EnvGuard g_mb("TONA_VRAM_RESERVE_MB", nullptr);
        EnvGuard g_ad("TONA_VRAM_RESERVE_ADAPTIVE", nullptr);
        EnvGuard g_dt("TONA_DETERMINISTIC", "1");
        const auto dcfg = VramReserveConfig::from_env(Priority::Balanced, 16 * GiB, false);
        EXPECT(!dcfg.adaptive);
        AdaptiveVramReserve tr(dcfg);
        EXPECT(tr.observe({16 * GiB, 12 * GiB, 0, 0.0}) == 1024 * MiB);
        EXPECT(tr.observed_other_bytes() == 4 * GiB);
        EXPECT(tr.effective_reserve_bytes() == 1024 * MiB);
    }
    // Explicit TONA_VRAM_RESERVE_MB sets the floor; adaptive follows the margin of the held memory above it unless
    // TONA_VRAM_RESERVE_ADAPTIVE=0.
    {
        EnvGuard g_mb("TONA_VRAM_RESERVE_MB", "1536");
        EnvGuard g_ad("TONA_VRAM_RESERVE_ADAPTIVE", nullptr);
        EnvGuard g_dt("TONA_DETERMINISTIC", nullptr);
        const auto cfg = VramReserveConfig::from_env(Priority::Tona, 16 * GiB, false);
        EXPECT(cfg.floor_bytes == 1536 * MiB && cfg.adaptive);
        AdaptiveVramReserve tr(cfg);
        EXPECT(tr.observe({16 * GiB, 15 * GiB, 0, 0.0}) == 1536 * MiB);
        EXPECT(tr.observe({16 * GiB, 16 * GiB - 3000 * MiB, 0, 1.0}) == 1536 * MiB);  // margin 450 MiB < floor
    }
    {
        EnvGuard g_mb("TONA_VRAM_RESERVE_MB", "1536");
        EnvGuard g_ad("TONA_VRAM_RESERVE_ADAPTIVE", "0");
        EnvGuard g_dt("TONA_DETERMINISTIC", nullptr);
        const auto cfg = VramReserveConfig::from_env(Priority::Balanced, 16 * GiB, false);
        EXPECT(cfg.floor_bytes == 1536 * MiB && !cfg.adaptive);
        EXPECT(startup_vram_reserve_bytes(cfg, 10 * GiB, 0) == 1536 * MiB);
    }
    // Backend-specific default_floor_mb (CUDA headless 768 MiB) honored when TONA_VRAM_RESERVE_MB is unset.
    {
        EnvGuard g_mb("TONA_VRAM_RESERVE_MB", nullptr);
        EnvGuard g_ad("TONA_VRAM_RESERVE_ADAPTIVE", nullptr);
        EnvGuard g_dt("TONA_DETERMINISTIC", nullptr);
        const auto cfg = VramReserveConfig::from_env(Priority::Balanced, 16 * GiB, false, 768);
        EXPECT(cfg.floor_bytes == 768 * MiB);
    }
}

void test_kv_pool_and_governor_integration() {
    VramReserveConfig cfg;
    cfg.floor_bytes = 256 * MiB;
    cfg.total_vram_bytes = 16 * GiB;
    AdaptiveVramReserve tr(cfg);

    KvPool pool;
    pool.init(4, Priority::Balanced, 256);
    VramMarks marks;
    marks.reserve = tr.effective_reserve_bytes();
    VramGovernor gov(marks, 8, 2, 100);

    // Calm start: 1.2 GiB free, desktop holds 500 MiB -> reserve stays at the 256 MiB floor, no shrink.
    const int64_t r0 = tr.observe({16 * GiB, 1200 * MiB, 16 * GiB - 1700 * MiB, 0.0});
    EXPECT(r0 == 256 * MiB);
    pool.set_vram_reserve_bytes(static_cast<size_t>(r0), static_cast<size_t>(tr.floor_bytes()),
                                static_cast<size_t>(tr.observed_other_bytes()), tr.adaptive());
    gov.set_reserve(r0);
    EXPECT(gov.sample(1200 * MiB, 0.0, false) == 0);
    EXPECT(pool.classify_vram(1200 * MiB) == PoolPressure::Calm);

    // Desktop launches browser + video call (other = 2400 MiB -> margin 360 MiB), free is now 80 MiB.
    const int64_t r1 = tr.observe({16 * GiB, 80 * MiB, 16 * GiB - 2480 * MiB, 1.0});
    EXPECT(r1 == 360 * MiB);
    pool.set_vram_reserve_bytes(static_cast<size_t>(r1), static_cast<size_t>(tr.floor_bytes()),
                                static_cast<size_t>(tr.observed_other_bytes()), tr.adaptive());
    gov.set_reserve(r1);
    EXPECT(pool.effective_reserve_bytes() == static_cast<size_t>(r1));
    EXPECT(pool.floor_reserve_bytes() == static_cast<size_t>(256 * MiB));
    EXPECT(pool.observed_other_vram_bytes() == static_cast<size_t>(2400 * MiB));
    // 80 MiB < 360/2 MiB: Short pressure in KvPool and governor shrinks elastic generations.
    EXPECT(pool.classify_vram(80 * MiB) == PoolPressure::Short);
    EXPECT(gov.sample(80 * MiB, 1.0, false) < 0);

    // KvPool refuses lowering headroom below configured floor.
    pool.set_vram_reserve_bytes(static_cast<size_t>(256 * MiB));
    EXPECT(pool.effective_reserve_bytes() == static_cast<size_t>(256 * MiB));

    // Rebased VramGovernor keeps rebase offset when adaptive reserve is unchanged, and raises R on spikes.
    VramMarks m2;
    VramGovernor rebased_gov(m2, 6, 1, 50);
    EXPECT(rebased_gov.sample(400 * MiB, 0.0, false) == 0 && rebased_gov.rebased());
    rebased_gov.set_reserve(1024 * MiB);  // unchanged -> stays at 400 MiB
    EXPECT(rebased_gov.reserve_bytes() == 400 * MiB);
    rebased_gov.set_reserve(2024 * MiB);  // +1000 MiB spike -> rises to 1400 MiB
    EXPECT(rebased_gov.reserve_bytes() == 1400 * MiB);
}

void test_edge_cases() {
    // Unknown total VRAM (0): safe pass-through at floor.
    VramReserveConfig cfg;
    cfg.floor_bytes = 1024 * MiB;
    cfg.total_vram_bytes = 0;
    AdaptiveVramReserve tr(cfg);
    EXPECT(tr.observe({0, 4 * GiB, 2 * GiB, 0.0}) == 1024 * MiB);
    // Out-of-bounds free or tona VRAM clamps other to 0 cleanly.
    EXPECT(tr.observe({16 * GiB, 20 * GiB, 0, 1.0}) == 1024 * MiB);
    EXPECT(tr.observed_other_bytes() == 0);
    EXPECT(tr.observe({16 * GiB, 10 * GiB, 12 * GiB, 2.0}) == 1024 * MiB);
    EXPECT(tr.observed_other_bytes() == 0);
}

}  // namespace

int main() {
    return tona::test::run("test_vram_reserve", [] {
        test_floors_across_priorities();
        test_fast_grow_and_margin_bounds();
        test_slow_decay_and_no_thrashing();
        test_small_8gb_vs_large_32gb_caps();
        test_reserve_on_cards_with_memory_held_by_others();
        test_start_and_monitors_agree();
        test_unified_deterministic_and_env_overrides();
        test_kv_pool_and_governor_integration();
        test_edge_cases();
    });
}
