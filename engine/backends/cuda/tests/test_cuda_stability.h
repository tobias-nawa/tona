// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for Issue #571 CUDA desktop stability: WDDM 2 s TDR chunk capping and flush cadence, proportional
// host headroom across 16/32/64 GB machines, and dynamic CudaVramMonitor hysteresis/sustained-pressure signaling.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/vram_tick.h"
#include "testing/test_support.h"

namespace tona::cuda::test_stability {

inline void test_wddm_chunk_and_flush(const Qwen35Hparams& hp) {
    constexpr size_t GiB = 1ull << 30;
    EXPECT(wddm_flush_layers(100) == 8);
    EXPECT(wddm_flush_layers(500) == 8);
    EXPECT(wddm_flush_layers(48) == 4);
    EXPECT(wddm_flush_layers(10) == 1);

    // Auto chunk under WDDM watchdog caps <= 1024 (<= 512 on <= 8 GB); headless and explicit overrides are untouched.
    EXPECT(choose_prefill_chunk(16384, 8 * GiB, 0, true) == 512);
    EXPECT(choose_prefill_chunk(16384, 12 * GiB, 0, true) == 1024);
    EXPECT(choose_prefill_chunk(16384, 24 * GiB, 0, true) == 1024);
    EXPECT(choose_prefill_chunk(16384, 12 * GiB, 0, false) == 2048);
    EXPECT(choose_prefill_chunk(16384, 24 * GiB, 2048, true) == 2048);
    EXPECT(choose_prefill_chunk(16384, 24 * GiB, -1, true) == 0);

    // Qwen4Exp and Nemotron-H planners respect has_watchdog on both 8 GB and 12+ GB cards.
    EXPECT(choose_q4_prefill_chunk(16384, 8 * GiB, 0, true) == 512);
    EXPECT(choose_q4_prefill_chunk(16384, 16 * GiB, 0, true) == 1024);
    EXPECT(choose_q4_prefill_chunk(16384, 64 * GiB, 0, true) == 1024);
    EXPECT(choose_q4_prefill_chunk(16384, 64 * GiB, 0, false) == 2048);
    EXPECT(choose_nh_prefill_chunk(16384, 8 * GiB, 0, true) == 512);
    EXPECT(choose_nh_prefill_chunk(16384, 16 * GiB, 0, true) == 1024);
    EXPECT(choose_nh_prefill_chunk(16384, 16 * GiB, 0, false) == 2048);

    // Auto borrow in plan_offload_vram must stay within the WDDM cap on 8 GB and 16 GB cards.
    const SeqLayout l = compute_seq_layout(hp);
    WeightPlan wp;
    wp.embedding = 300ull << 20;
    wp.dense = 1400ull << 20;
    wp.expert_bytes = 2039808ull;
    wp.experts = wp.expert_bytes * 40 * 256;
    OffloadLimits lim;
    lim.max_ctx = 16384;
    lim.free_vram = 8000ull << 20;
    lim.free_ram_bytes = 64 * GiB;
    lim.has_watchdog = true;
    EXPECT(plan_offload_vram(wp, hp, l, lim).prefill_chunk <= 512);
    lim.free_vram = 15850ull << 20;
    EXPECT(plan_offload_vram(wp, hp, l, lim).prefill_chunk == 1024);
}

// One rule for the pinned experts of every CUDA model (plan_host_tier): R stays free, Tona's total stays under the cap,
// and the pinned bytes never fall when the cap or the free RAM grows, also across the step from partial to full
inline void test_host_tier_rule() {
    constexpr size_t GB = 1000ull * 1000 * 1000;
    WeightPlan wp;
    wp.experts = 21 * GB;
    wp.expert_bytes = 2000000;
    for (bool pieces : {false, true}) {
        for (size_t total : {16 * GB, 32 * GB, 64 * GB}) {
            size_t last_cap_pin = 0;
            for (size_t cap = 4 * GB; cap <= 60 * GB; cap += GB / 2) {
                OffloadLimits lim;
                lim.total_ram_bytes = total, lim.free_ram_bytes = total - 5 * GB, lim.ram_cap_bytes = cap;
                OffloadPlan p;
                plan_host_tier(wp, lim, p, pieces);
                const size_t leave = cuda_host_headroom_bytes(total, lim.priority);
                EXPECT(p.pinned_ram_bytes + leave <= std::max(lim.free_ram_bytes, leave));  // R stays free
                EXPECT(p.pinned_ram_bytes == 0 || p.pinned_ram_bytes + backend::host_own_bytes(true) <= cap);
                EXPECT(p.pinned_ram_bytes >= last_cap_pin);  // the cap only grows the pin
                last_cap_pin = p.pinned_ram_bytes;
            }
            size_t last_free_pin = 0;
            for (size_t free = 0; free <= total; free += GB / 2) {
                OffloadLimits lim;
                lim.total_ram_bytes = total, lim.free_ram_bytes = free, lim.ram_cap_bytes = 0;
                OffloadPlan p;
                plan_host_tier(wp, lim, p, pieces);
                EXPECT(p.pinned_ram_bytes >= last_free_pin);
                last_free_pin = p.pinned_ram_bytes;
            }
        }
    }
    // 32 GB machine, cap 19 GB (the installer's share): was 12.6 GB pinned, now the cap less 3 GB in pieces
    OffloadLimits lim;
    lim.total_ram_bytes = 32 * GB, lim.free_ram_bytes = 27 * GB, lim.ram_cap_bytes = 19 * GB;
    OffloadPlan part;
    plan_host_tier(wp, lim, part, true);
    EXPECT(part.pinned_ram_bytes == 16 * GB);
    OffloadPlan none;
    plan_host_tier(wp, lim, none, false);  // all or none: 14.5 GB do not hold 21 GB
    EXPECT(none.pinned_ram_bytes == 0);
}

inline void test_proportional_host_headroom(const Qwen35Hparams& hp) {
    constexpr size_t GB = 1000ull * 1000 * 1000;
    tona::test::unset_env("TONA_TEST_STASH_RESERVE_GB");

    // Floor at 4.5 GB when total RAM is unknown or 16 GB (0.20 * 16 = 3.2 GB < 4.5 GB).
    EXPECT(cuda_host_headroom_bytes(0, backend::Priority::Balanced) == 4500ull * 1000 * 1000);
    EXPECT(cuda_host_headroom_bytes(16 * GB, backend::Priority::Balanced) == 4500ull * 1000 * 1000);
    EXPECT(cuda_host_headroom_bytes(16 * GB, backend::Priority::Work) == 4500ull * 1000 * 1000);

    // Scales smoothly across 32 GB (20% = 6.4 GB) and 64 GB desktops (Work 10, Balanced 8, Tona 6 GB).
    EXPECT(cuda_host_headroom_bytes(32 * GB, backend::Priority::Work) == 6400ull * 1000 * 1000);
    EXPECT(cuda_host_headroom_bytes(32 * GB, backend::Priority::Balanced) == 6400ull * 1000 * 1000);
    EXPECT(cuda_host_headroom_bytes(32 * GB, backend::Priority::Tona) == 6000ull * 1000 * 1000);
    EXPECT(cuda_host_headroom_bytes(64 * GB, backend::Priority::Work) == 10 * GB);
    EXPECT(cuda_host_headroom_bytes(64 * GB, backend::Priority::Balanced) == 8 * GB);
    EXPECT(cuda_host_headroom_bytes(64 * GB, backend::Priority::Tona) == 6 * GB);

    // plan_host_tier honors proportional 64 GB Work headroom (10 GB) instead of old 4.5 GB constant.
    const SeqLayout l = compute_seq_layout(hp);
    WeightPlan wp;
    wp.embedding = 500ull * 1000 * 1000;
    wp.dense = 1400ull * 1000 * 1000;
    wp.expert_bytes = 2000000ull;
    wp.experts = 20 * GB;
    OffloadLimits lim;
    lim.max_ctx = 4096;
    lim.free_vram = 16 * GB;
    lim.total_ram_bytes = 64 * GB;
    lim.priority = backend::Priority::Work;
    lim.free_ram_bytes = 28 * GB;  // 28 - 10 = 18 GB < 20 GB -> pins the 18 GB of layers that fit, no host_embd
    const OffloadPlan part = plan_offload_vram(wp, hp, l, lim);
    EXPECT(part.pin_experts && !part.host_embd && part.pin_expert_bytes == 18 * GB);
    lim.free_ram_bytes = 10 * GB;  // nothing left after the headroom -> must not pin
    EXPECT(!plan_offload_vram(wp, hp, l, lim).pin_experts);
    lim.free_ram_bytes = 28 * GB;
    lim.free_ram_bytes = 31 * GB;  // 31 - 10 = 21 GB >= 20.5 GB -> pins experts and host_embd
    const OffloadPlan ok = plan_offload_vram(wp, hp, l, lim);
    EXPECT(ok.pin_experts && ok.host_embd);
}

inline void test_vram_tick_disabled_modes() {
    constexpr size_t GiB = 1ull << 30;
    tona::test::unset_env("TONA_VRAM_RESERVE_MB");
    tona::test::unset_env("TONA_VRAM_RESERVE_ADAPTIVE");
    tona::test::unset_env("TONA_DETERMINISTIC");

    // Integrated UMA disables dynamic VRAM tick.
    backend::VramPressureMonitor uma = make_cuda_vram_monitor(128 * GiB, false, true, backend::Priority::Balanced);
    EXPECT(!uma.enabled());
    EXPECT(!uma.sample(128 * GiB, 2 * GiB, 60 * GiB, 10.0));
    EXPECT(!uma.take_park_request());

    // TONA_DETERMINISTIC=1 disables dynamic VRAM tick.
    tona::test::set_env("TONA_DETERMINISTIC", "1");
    backend::VramPressureMonitor det = make_cuda_vram_monitor(16 * GiB, true, false, backend::Priority::Balanced);
    EXPECT(!det.enabled());
    tona::test::unset_env("TONA_DETERMINISTIC");
}

inline void test_vram_tick_sustained_pressure_and_hysteresis() {
    constexpr size_t MiB = 1ull << 20;
    constexpr size_t GiB = 1ull << 30;
    tona::test::unset_env("TONA_VRAM_RESERVE_MB");
    tona::test::unset_env("TONA_VRAM_RESERVE_ADAPTIVE");
    tona::test::unset_env("TONA_DETERMINISTIC");

    // 16 GB display card (1 GiB floor), Tona holds 12 GiB.
    backend::VramPressureMonitor mon = make_cuda_vram_monitor(16 * GiB, true, false, backend::Priority::Work);
    EXPECT(mon.enabled());
    EXPECT(mon.due(0.0));
    // Quiet baseline: 3 GiB free (1 GiB other desktop VRAM).
    EXPECT(mon.sample(16 * GiB, 3 * GiB, 12 * GiB, 0.0));
    EXPECT(!mon.due(0.1));
    EXPECT(mon.due(0.25));
    EXPECT(!mon.take_park_request());

    // Brief spike (< 5 s): desktop grabs 3.5 GiB -> only 500 MiB free (< eff / 2), then recovers at t = 4.0 s.
    EXPECT(mon.sample(16 * GiB, 500 * MiB, 12 * GiB, 1.0));
    EXPECT(mon.sample(16 * GiB, 500 * MiB, 12 * GiB, 3.5));
    EXPECT(!mon.take_park_request());
    EXPECT(mon.sample(16 * GiB, 4 * GiB, 12 * GiB, 4.0));
    EXPECT(!mon.take_park_request());

    // Sustained spike (>= 5 s): free drops to 400 MiB from t = 10.0 s to t = 15.0 s -> signals park ONCE.
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 10.0));
    EXPECT(!mon.take_park_request());
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 14.5));
    EXPECT(!mon.take_park_request());
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 15.0));
    EXPECT(mon.park_pending());
    EXPECT(mon.take_park_request());
    EXPECT(!mon.take_park_request());

    // Edge-triggered while low and inside hysteresis band [eff/2, eff): does not re-fire until free >= eff.
    const size_t eff = static_cast<size_t>(mon.snapshot().effective_reserve_bytes);
    EXPECT(eff == 1 * GiB);  // the floor of the display card: the 3.5 GiB held by others are not added
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 21.0));
    EXPECT(!mon.take_park_request());
    EXPECT(mon.sample(16 * GiB, eff / 2 + 64 * MiB, 12 * GiB, 22.0));
    EXPECT(mon.sample(16 * GiB, 400 * MiB, 12 * GiB, 28.0));
    EXPECT(!mon.take_park_request());

    // Full recovery (>= eff) re-arms the monitor for a future sustained spike.
    EXPECT(mon.sample(16 * GiB, eff + 256 * MiB, 12 * GiB, 30.0));
    EXPECT(mon.sample(16 * GiB, 300 * MiB, 12 * GiB, 31.0));
    EXPECT(mon.sample(16 * GiB, 300 * MiB, 12 * GiB, 36.0));
    EXPECT(mon.take_park_request());
}

inline void run_all(const Qwen35Hparams& hp) {
    test_wddm_chunk_and_flush(hp);
    test_proportional_host_headroom(hp);
    test_host_tier_rule();
    test_vram_tick_disabled_modes();
    test_vram_tick_sustained_pressure_and_hysteresis();
}

}  // namespace tona::cuda::test_stability
