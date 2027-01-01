// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure-host CPU unit tests for HIP desktop stability (#572): desktop CU reserve formula in work mode and
// decoupled live vram_tick() telemetry + Work-priority slot parking.
#include <cstdint>

#include "backends/hip/platform/cu_mask.h"
#include "backends/hip/platform/vram_tick_logic.h"
#include "core/memory/kv_pool.h"
#include "core/memory/priority.h"
#include "core/memory/vram_governor.h"
#include "core/memory/vram_reserve.h"
#include "testing/test_support.h"

namespace {

using tona::backend::AdaptiveVramReserve;
using tona::backend::KvPool;
using tona::backend::Priority;
using tona::backend::VramGovernor;
using tona::backend::VramMarks;
using tona::backend::VramReserveConfig;
using namespace tona::gpu;

constexpr int64_t kGiB = 1024ll * 1024 * 1024;
constexpr int64_t kMiB = 1024ll * 1024;

void test_desktop_cu_reserve_formula() {
    // Unset TONA_FREE_CUS (-1): work priority reserves clamp(cus / 8, 2, 4) on GPUs with >= 24 CUs
    EXPECT(hip_default_free_cus(0, true, -1) == 0);
    EXPECT(hip_default_free_cus(8, true, -1) == 0);
    EXPECT(hip_default_free_cus(16, true, -1) == 0);
    EXPECT(hip_default_free_cus(23, true, -1) == 0);
    EXPECT(hip_default_free_cus(24, true, -1) == 3);
    EXPECT(hip_default_free_cus(32, true, -1) == 4);  // RX 9060 XT (32 CUs) -> 4 free CUs (0:0-27)
    EXPECT(hip_default_free_cus(60, true, -1) == 4);  // RX 7800 XT (60 CUs) -> capped at 4
    EXPECT(hip_default_free_cus(64, true, -1) == 4);  // RX 9070 XT (64 CUs) -> capped at 4
    EXPECT(cu_mask_string(32, hip_default_free_cus(32, true, -1)) == "0:0-27");
    EXPECT(cu_mask_string(64, hip_default_free_cus(64, true, -1)) == "0:0-59");

    // Non-work priority (balanced / tona) and deterministic golden mode reserve 0 CUs when unset
    EXPECT(hip_default_free_cus(32, false, -1) == 0);
    EXPECT(hip_default_free_cus(64, false, -1) == 0);
    EXPECT(hip_default_free_cus(32, true, -1, true) == 0);
    EXPECT(hip_default_free_cus(64, true, -1, true) == 0);

    // Explicit TONA_FREE_CUS override always takes precedence (including 0 to disable in work mode)
    EXPECT(hip_default_free_cus(32, true, 0) == 0);
    EXPECT(hip_default_free_cus(32, false, 4) == 4);
    EXPECT(hip_default_free_cus(32, true, 8, true) == 8);
    EXPECT(hip_default_free_cus(16, true, 4) == 4);
}

void test_vram_tick_decoupled_work_mode() {
    // Non-deterministic run stays alive even when elastic governor is off; deterministic + elastic off pauses polling
    EXPECT(vram_tick_should_poll(false, false));
    EXPECT(vram_tick_should_poll(true, false));
    EXPECT(vram_tick_should_poll(true, true));
    EXPECT(!vram_tick_should_poll(false, true));

    // Simulate 16 GiB GPU in Work priority with TONA_VRAM_GOVERNOR=0 (elastic_active=false)
    VramReserveConfig cfg;
    cfg.floor_bytes = 2048 * kMiB;
    cfg.total_vram_bytes = 16 * kGiB;
    cfg.adaptive = true;
    AdaptiveVramReserve reserve(cfg);
    KvPool pool;
    pool.init(2, Priority::Work, 2048);

    // Calm start: Tona holds 11 GiB, desktop holds 1 GiB -> 4 GiB free (well above 2 GiB reserve)
    const VramTickResult calm =
        vram_tick_step(reserve, pool, nullptr, {{16 * kGiB, 4 * kGiB, 11 * kGiB, 1.0}, false, false});
    EXPECT(!calm.request_park && calm.elastic_delta == 0);
    EXPECT(calm.effective_reserve >= cfg.floor_bytes);
    EXPECT(pool.observed_other_vram_bytes() == static_cast<size_t>(1 * kGiB));

    // Mid-session desktop spike: browser + IDE take 4.5 GiB -> only 0.5 GiB free (< half of reserve)
    const VramTickResult spike =
        vram_tick_step(reserve, pool, nullptr, {{16 * kGiB, 512 * kMiB, 11 * kGiB, 2.0}, false, false});
    EXPECT(spike.request_park);
    EXPECT(spike.elastic_delta == 0);                    // elastic pool stays untouched when governor is off
    EXPECT(spike.effective_reserve == cfg.floor_bytes);  // the use of others is not part of the reserve
    EXPECT(pool.effective_reserve_bytes() == static_cast<size_t>(spike.effective_reserve));
    EXPECT(pool.observed_other_vram_bytes() == static_cast<size_t>(4608 * kMiB));

    // Zero total VRAM (sysfs unavailable) is a safe no-op
    const VramTickResult bad = vram_tick_step(reserve, pool, nullptr, {{0, 0, 0, 3.0}, false, false});
    EXPECT(!bad.request_park && bad.elastic_delta == 0 && bad.effective_reserve == 0);
}

void test_vram_tick_balanced_and_elastic() {
    // Balanced mode updates live telemetry without setting park_request_
    VramReserveConfig cfg;
    cfg.floor_bytes = 1024 * kMiB;
    cfg.total_vram_bytes = 8 * kGiB;  // check small 8 GiB GPU cap too
    cfg.adaptive = true;
    AdaptiveVramReserve reserve(cfg);
    KvPool bal_pool;
    bal_pool.init(2, Priority::Balanced, 1024);

    const VramTickResult low_bal =
        vram_tick_step(reserve, bal_pool, nullptr, {{8 * kGiB, 256 * kMiB, 5 * kGiB, 1.0}, false, false});
    EXPECT(!low_bal.request_park && low_bal.elastic_delta == 0);
    EXPECT(low_bal.effective_reserve == cfg.floor_bytes);
    EXPECT(low_bal.effective_reserve <= 4 * kGiB);  // never above half the 8 GiB card

    // With elastic governor active, vram_tick_step updates governor reserve and forwards shrink delta
    VramMarks marks;
    marks.reserve = 2048 * kMiB;
    marks.step_bytes = 512 * kMiB;
    VramGovernor gov(marks, 4, 0, 8);
    KvPool work_pool;
    work_pool.init(2, Priority::Work, 2048);
    AdaptiveVramReserve work_res({2048 * kMiB, 16 * kGiB, true, false});

    // Establish baseline above shrink mark, then drop free VRAM sharply
    const VramTickResult t0 =
        vram_tick_step(work_res, work_pool, &gov, {{16 * kGiB, 4 * kGiB, 11 * kGiB, 0.0}, true, false});
    EXPECT(!t0.request_park && t0.elastic_delta == 0);
    const VramTickResult t1 =
        vram_tick_step(work_res, work_pool, &gov, {{16 * kGiB, 512 * kMiB, 11 * kGiB, 1.0}, true, false});
    EXPECT(t1.request_park && t1.elastic_delta < 0);

    // Fake-free path bypasses reserve.observe() while still stepping governor and pool
    const VramTickResult fake = vram_tick_step(work_res, work_pool, &gov, {{0, 256 * kMiB, 0, 2.0}, true, true});
    EXPECT(fake.request_park && fake.effective_reserve == 0);
}

}  // namespace

int main() {
    test_desktop_cu_reserve_formula();
    test_vram_tick_decoupled_work_mode();
    test_vram_tick_balanced_and_elastic();
    return tona::test::finish("hip_desktop_stability");
}
