// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Core layout detection: Linux sysfs tables, Win32 EfficiencyClass classification, and sysfs tree parsing.
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "base/core_layout.h"
#include "testing/test_support.h"

namespace {

using tona::core_layout::count_performance_cores_from_efficiency_classes;
using tona::core_layout::detect_performance_cores;
using tona::core_layout::LogicalCpu;
using tona::core_layout::performance_cores;
using tona::core_layout::read_sysfs_dir;

void add_cores(std::vector<LogicalCpu>& v, int first_core, int n_cores, int smt, long perf) {
    for (int c = 0; c < n_cores; ++c) {
        for (int t = 0; t < smt; ++t) v.push_back({0, first_core + c, perf});
    }
}

void write_text(const std::filesystem::path& path, const std::string& text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream f(path);
    f << text << '\n';
}

void write_sysfs_cpu(const std::filesystem::path& root, int idx, int pkg, int core, long cap, long freq) {
    const std::filesystem::path base = root / ("cpu" + std::to_string(idx));
    write_text(base / "topology/core_id", std::to_string(core));
    write_text(base / "topology/physical_package_id", std::to_string(pkg));
    if (cap > 0) write_text(base / "cpu_capacity", std::to_string(cap));
    if (freq > 0) write_text(base / "cpufreq/cpuinfo_max_freq", std::to_string(freq));
}

void test_linux_tables() {
    std::vector<LogicalCpu> raptor;  // 8 P cores with SMT (5.7 GHz) and 16 E cores (4.3 GHz)
    add_cores(raptor, 0, 8, 2, 5700000);
    add_cores(raptor, 8, 16, 1, 4300000);
    EXPECT(performance_cores(raptor) == 8);

    std::vector<LogicalCpu> epyc;  // 64 uniform cores with SMT
    add_cores(epyc, 0, 64, 2, 3400000);
    EXPECT(performance_cores(epyc) == 0);

    std::vector<LogicalCpu> turbo;  // uniform cores with 6% favored-core turbo spread (>= 0.85 ratio)
    add_cores(turbo, 0, 4, 2, 5400000);
    add_cores(turbo, 4, 12, 2, 5100000);
    EXPECT(performance_cores(turbo) == 0);

    std::vector<LogicalCpu> biglittle;  // Arm big.LITTLE by cpu_capacity
    add_cores(biglittle, 0, 4, 1, 1024);
    add_cores(biglittle, 4, 4, 1, 512);
    EXPECT(performance_cores(biglittle) == 4);

    std::vector<LogicalCpu> unknown;
    add_cores(unknown, 0, 8, 2, 0);
    EXPECT(performance_cores(unknown) == 0);
    EXPECT(performance_cores({}) == 0);

    std::vector<LogicalCpu> two_pkg;  // core ids repeat per package
    for (int p = 0; p < 2; ++p) {
        for (int c = 0; c < 4; ++c) two_pkg.push_back({p, c, c < 2 ? 5000000L : 3000000L});
    }
    EXPECT(performance_cores(two_pkg) == 4);

    // SMT siblings with differing reported speed on one core: fastest sibling represents the core
    std::vector<LogicalCpu> smt_max = {{0, 0, 4000000}, {0, 0, 5600000}, {0, 1, 3800000}};
    EXPECT(performance_cores(smt_max) == 1);

    // Intel CPUID 0x1A core types (0x40 Core P-core, 0x20 Atom E-core): Arrow Lake 8P+12E (no SMT) and P-only cpuset
    std::vector<LogicalCpu> arrow_lake;
    add_cores(arrow_lake, 0, 8, 1, 0x40);
    add_cores(arrow_lake, 8, 12, 1, 0x20);
    EXPECT(performance_cores(arrow_lake) == 8);

    std::vector<LogicalCpu> p_only_cpuset;
    add_cores(p_only_cpuset, 0, 8, 1, 0x40);
    EXPECT(performance_cores(p_only_cpuset) == 0);
}

void test_efficiency_classes() {
    EXPECT(count_performance_cores_from_efficiency_classes({}) == 0);

    const std::array<uint8_t, 1> single = {1};
    EXPECT(count_performance_cores_from_efficiency_classes(single) == 0);

    const std::vector<uint8_t> uniform_zero(16, 0);
    EXPECT(count_performance_cores_from_efficiency_classes(uniform_zero) == 0);

    const std::vector<uint8_t> uniform_one(16, 1);
    EXPECT(count_performance_cores_from_efficiency_classes(uniform_one) == 0);

    // Intel 8P+16E (interleaved order, P=1, E=0)
    std::vector<uint8_t> hybrid_8p_16e;
    for (int i = 0; i < 8; ++i) {
        hybrid_8p_16e.push_back(1);
        hybrid_8p_16e.push_back(0);
        hybrid_8p_16e.push_back(0);
    }
    EXPECT(count_performance_cores_from_efficiency_classes(hybrid_8p_16e) == 8);

    // Intel 6P+8E (P=1, E=0)
    std::vector<uint8_t> hybrid_6p_8e(6, 1);
    hybrid_6p_8e.insert(hybrid_6p_8e.end(), 8, 0);
    EXPECT(count_performance_cores_from_efficiency_classes(hybrid_6p_8e) == 6);

    // Three-tier hybrid (6P=2, 8E=1, 2LPE=0)
    std::vector<uint8_t> hybrid_three_tier(6, 2);
    hybrid_three_tier.insert(hybrid_three_tier.end(), 8, 1);
    hybrid_three_tier.insert(hybrid_three_tier.end(), 2, 0);
    EXPECT(count_performance_cores_from_efficiency_classes(hybrid_three_tier) == 6);
}

void test_sysfs_parsing() {
    tona::test::TempDir dir("core_layout");

    // Empty root returns no CPUs
    const std::filesystem::path empty_root = dir.path() / "empty";
    std::filesystem::create_directories(empty_root);
    EXPECT(read_sysfs_dir(empty_root.string()).empty());

    // cpu_capacity with an offline CPU skipped in the middle (4 big + 4 little, 1 offline)
    const std::filesystem::path cap_root = dir.path() / "cap";
    for (int i = 0; i < 4; ++i) write_sysfs_cpu(cap_root, i, 0, i, 1024, 0);
    write_text(cap_root / "cpu4/online", "0");  // offline: no topology directory
    for (int i = 0; i < 4; ++i) write_sysfs_cpu(cap_root, 5 + i, 0, 4 + i, 512, 0);
    EXPECT(performance_cores(read_sysfs_dir(cap_root.string())) == 4);

    // Fallback to cpufreq/cpuinfo_max_freq: 2 P cores with SMT + 4 E cores
    const std::filesystem::path freq_root = dir.path() / "freq";
    write_sysfs_cpu(freq_root, 0, 0, 0, 0, 5700000);
    write_sysfs_cpu(freq_root, 1, 0, 0, 0, 5700000);
    write_sysfs_cpu(freq_root, 2, 0, 1, 0, 5700000);
    write_sysfs_cpu(freq_root, 3, 0, 1, 0, 5700000);
    for (int i = 0; i < 4; ++i) write_sysfs_cpu(freq_root, 4 + i, 0, 2 + i, 0, 4300000);
    EXPECT(performance_cores(read_sysfs_dir(freq_root.string())) == 2);

    // Host smoke check: never negative
    EXPECT(detect_performance_cores() >= 0);
}

}  // namespace

int main() {
    return tona::test::run("core_layout", [] {
        test_linux_tables();
        test_efficiency_classes();
        test_sysfs_parsing();
    });
}
