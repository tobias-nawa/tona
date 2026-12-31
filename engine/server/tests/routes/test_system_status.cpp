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
        test_live_system_status();
    });
}
