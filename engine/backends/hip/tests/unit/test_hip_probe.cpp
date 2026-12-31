// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// gpu/device_probe.h: the gfx target of a KFD node and the check against the build's targets, on a fake topology
#include <filesystem>
#include <fstream>
#include <string>

#include "backends/hip/platform/device_probe.h"
#include "testing/test_support.h"

using namespace tona::gpu;

namespace {

void write_node(const std::filesystem::path& root, int id, const std::string& text) {
    std::filesystem::create_directories(root / std::to_string(id));
    std::ofstream(root / std::to_string(id) / "properties") << text;
}

void test_target_names() {
    EXPECT(kfd_gfx_target("simd_count 64\ngfx_target_version 120000\n") == "gfx1200");
    EXPECT(kfd_gfx_target("gfx_target_version 120001\n") == "gfx1201");
    EXPECT(kfd_gfx_target("gfx_target_version 100306\n") == "gfx1036");
    EXPECT(kfd_gfx_target("gfx_target_version 90010\n") == "gfx90a");  // minor and stepping are hex digits
    EXPECT(kfd_gfx_target("cpu_cores_count 16\ngfx_target_version 0\n").empty());
    EXPECT(kfd_gfx_target("").empty());
    EXPECT(format_hip_arch_name("gfx1200") == "hip-gfx1200");
    EXPECT(format_hip_arch_name("gfx1200:xnack-") == "hip-gfx1200");
    EXPECT(format_hip_arch_name("gfx1101:sramecc+:xnack-") == "hip-gfx1101");
    EXPECT(format_hip_arch_name("gfx1151") == "hip-gfx1151");
    EXPECT(format_hip_arch_name("") == "hip");
}

void test_cu_and_chunk_formulas() {
    EXPECT(hip_ministral3_attn_splits(0) == 32 && hip_ministral3_attn_splits(4) == 16);
    EXPECT(hip_ministral3_attn_splits(16) == 32 && hip_ministral3_attn_splits(32) == 64);
    EXPECT(hip_ministral3_attn_splits(128) == 128);
    EXPECT(hip_inkling_attn_splits(0) == 16 && hip_inkling_attn_splits(4) == 8);
    EXPECT(hip_inkling_attn_splits(16) == 16 && hip_inkling_attn_splits(32) == 32);
    EXPECT(hip_inkling_attn_splits(128) == 64);
    constexpr size_t kPerTok = 240ULL * 1024;
    constexpr size_t kW8 = 80ULL << 20;
    EXPECT(hip_ministral3_prefill_chunk(2LL << 30, kPerTok, kW8) == 2048);
    EXPECT(hip_ministral3_prefill_chunk(650LL << 20, kPerTok, kW8) == 1024);
    EXPECT(hip_ministral3_prefill_chunk(460LL << 20, kPerTok, kW8) == 512);
    EXPECT(hip_ministral3_prefill_chunk(200LL << 20, kPerTok, kW8) == 256);
}

void test_build_targets(const tona::test::TempDir& dir) {
    const std::filesystem::path nodes = dir.path() / "nodes";
    write_node(nodes, 0, "cpu_cores_count 16\ngfx_target_version 0\n");
    write_node(nodes, 1, "gfx_target_version 100306\n");
    write_node(nodes, 2, "gfx_target_version 120000\n");
    std::string why;
    EXPECT(has_gfx_target(nodes.string(), {"gfx1200"}, why));
    EXPECT(has_gfx_target(nodes.string(), {"gfx1201", "gfx1200"}, why));
    EXPECT(!has_gfx_target(nodes.string(), {"gfx1201"}, why));
    // NOLINTNEXTLINE(readability-container-contains): keep HIP backend C++20-clean for WIN32
    EXPECT(why.find("gfx1036") != std::string::npos && why.find("gfx1200") != std::string::npos &&
           why.find("built for gfx1201") != std::string::npos);
    EXPECT(!has_gfx_target((dir.path() / "missing").string(), {"gfx1200"}, why));
    EXPECT(why == "no GPU in the KFD topology");
}

}  // namespace

int main() {
    return tona::test::run("hip probe", [] {
        const tona::test::TempDir dir("hip-probe");
        test_target_names();
        test_cu_and_chunk_formulas();
        test_build_targets(dir);
    });
}
