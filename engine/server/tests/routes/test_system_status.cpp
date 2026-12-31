// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for cross-platform host RAM queries (base/host_mem.h) and /status GPU + RAM formatting (system_status).
#include <cstdint>

#include "base/host_mem.h"
#include "server/routes/system_status.h"
#include "server/scheduler/model_scheduler.h"
#include "testing/test_support.h"

namespace {

using namespace tona::server;

void test_host_mem_queries() {
    const uint64_t total = tona::base::total_ram_bytes();
    const uint64_t avail = tona::base::available_ram_bytes();
    const uint64_t held = tona::base::held_ram_bytes();
    EXPECT(total > 0);
    EXPECT(avail > 0 && avail <= total);
    EXPECT(held <= total);
}

void test_format_discrete_gpu() {
    GpuStatus g;
    g.vram_total = 24.0 * 1024.0 * 1024.0 * 1024.0;
    g.vram_used = 4.0 * 1024.0 * 1024.0 * 1024.0;
    g.busy = 15.0;
    g.temp_c = 42.0;
    const uint64_t ram_total = 64ULL << 30;
    const uint64_t ram_avail = 48ULL << 30;
    const json out = format_system_status(g, ram_total, ram_avail);
    EXPECT(!out["gpu"].contains("unified"));
    EXPECT(out["gpu"]["vram_total"].get<double>() == g.vram_total);
    EXPECT(out["gpu"]["vram_used"].get<double>() == g.vram_used);
    EXPECT(out["ram"]["total"].get<double>() == static_cast<double>(ram_total));
    EXPECT(out["ram"]["available"].get<double>() == static_cast<double>(ram_avail));

    const HardwareBudget hw = hardware_budget_from_status(out);
    EXPECT(!hw.unified);
    EXPECT(hw.vram_total_bytes == static_cast<int64_t>(g.vram_total));
    EXPECT(hw.ram_total_bytes == static_cast<int64_t>(ram_total));
}

void test_format_unified_gpu() {
    GpuStatus g;
    g.unified = true;
    const uint64_t ram_total = 32ULL << 30;
    const uint64_t ram_avail = 20ULL << 30;
    const json out = format_system_status(g, ram_total, ram_avail);
    EXPECT(out["gpu"].value("unified", false));
    EXPECT(out["gpu"]["vram_total"].get<double>() < 0.0);

    const HardwareBudget hw = hardware_budget_from_status(out);
    EXPECT(hw.unified);
    EXPECT(hw.vram_total_bytes == 0);
    EXPECT(hw.ram_total_bytes == static_cast<int64_t>(ram_total));
}

void test_pick_primary_gpu() {
    GpuStatus igpu;
    igpu.vram_total = 512.0 * 1024.0 * 1024.0;
    igpu.vram_used = 128.0 * 1024.0 * 1024.0;
    igpu.temp_c = 40.0;

    GpuStatus dgpu;
    dgpu.vram_total = 24.0 * 1024.0 * 1024.0 * 1024.0;
    dgpu.vram_used = 2.0 * 1024.0 * 1024.0 * 1024.0;
    dgpu.temp_c = 55.0;

    // Hybrid system (e.g., Ryzen iGPU + discrete NVIDIA): larger VRAM wins.
    const GpuStatus both_b_larger = pick_primary_gpu(igpu, true, dgpu, true);
    EXPECT(both_b_larger.vram_total == dgpu.vram_total);
    EXPECT(both_b_larger.temp_c == dgpu.temp_c);

    // Reverse order: larger VRAM in first slot wins.
    const GpuStatus both_a_larger = pick_primary_gpu(dgpu, true, igpu, true);
    EXPECT(both_a_larger.vram_total == dgpu.vram_total);
    EXPECT(both_a_larger.temp_c == dgpu.temp_c);

    // Single valid probe ignores unpopulated/stale data in the other slot.
    const GpuStatus only_a = pick_primary_gpu(igpu, true, dgpu, false);
    EXPECT(only_a.vram_total == igpu.vram_total);
    const GpuStatus only_b = pick_primary_gpu(dgpu, false, igpu, true);
    EXPECT(only_b.vram_total == igpu.vram_total);

    // Neither probe succeeded: default sentinel values.
    const GpuStatus none = pick_primary_gpu(igpu, false, dgpu, false);
    EXPECT(none.vram_total < 0.0);

    // Equal VRAM tie breaks to first argument.
    GpuStatus tie_b = igpu;
    tie_b.temp_c = 70.0;
    const GpuStatus tied = pick_primary_gpu(igpu, true, tie_b, true);
    EXPECT(tied.temp_c == igpu.temp_c);
}

void test_live_system_status() {
    const json out = system_status();
    EXPECT(out.contains("gpu") && out["gpu"].is_object());
    EXPECT(out.contains("ram") && out["ram"].is_object());
    EXPECT(out["ram"]["total"].get<double>() > 0.0);
    EXPECT(out["ram"]["available"].get<double>() > 0.0);
}

}  // namespace

int main() {
    return tona::test::run("test_system_status", [] {
        test_host_mem_queries();
        test_format_discrete_gpu();
        test_format_unified_gpu();
        test_pick_primary_gpu();
        test_live_system_status();
    });
}
