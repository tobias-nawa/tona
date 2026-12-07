// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "base/core_layout.h"

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <map>
#include <utility>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(_WIN32)
#include <windows.h>
#endif

namespace tona::core_layout {

namespace {

bool read_long(const std::string& path, long& v) {
    std::ifstream f(path);
    return static_cast<bool>(f >> v);
}

#if defined(__APPLE__)
int detect_macos_performance_cores() {
    int levels = 0;
    int perf = 0;
    size_t n = sizeof(levels);
    if (sysctlbyname("hw.nperflevels", &levels, &n, nullptr, 0) != 0 || levels < 2) return 0;
    n = sizeof(perf);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &n, nullptr, 0) != 0) return 0;
    return perf;
}
#elif defined(_WIN32)
int detect_windows_performance_cores() {
    DWORD len = 0;
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len) ||
        GetLastError() != ERROR_INSUFFICIENT_BUFFER || len == 0) {
        return 0;
    }
    std::vector<uint8_t> buf(len);
    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len)) return 0;
    std::vector<uint8_t> classes;
    DWORD offset = 0;
    constexpr DWORD kHeaderBytes = sizeof(LOGICAL_PROCESSOR_RELATIONSHIP) + sizeof(DWORD);
    constexpr DWORD kMinCoreEntry = static_cast<DWORD>(offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor) +
                                                       offsetof(PROCESSOR_RELATIONSHIP, Reserved));
    while (offset + kHeaderBytes <= len) {
        const auto* entry = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + offset);
        if (entry->Size < kHeaderBytes || entry->Size > len - offset) break;
        if (entry->Relationship == RelationProcessorCore && entry->Size >= kMinCoreEntry) {
            classes.push_back(static_cast<uint8_t>(entry->Processor.EfficiencyClass));
        }
        offset += entry->Size;
    }
    return count_performance_cores_from_efficiency_classes(classes);
}
#endif

}  // namespace

int performance_cores(std::span<const LogicalCpu> cpus) {
    std::map<std::pair<int, int>, long> core_perf;  // (package, core) -> speed of its fastest logical CPU
    for (const LogicalCpu& c : cpus) {
        if (c.perf <= 0) return 0;
        long& p = core_perf[{c.package, c.core}];
        if (c.perf > p) p = c.perf;
    }
    long fastest = 0;
    long slowest = 0;
    for (const auto& [id, p] : core_perf) {
        fastest = std::max(fastest, p);
        slowest = slowest == 0 ? p : std::min(slowest, p);
    }
    if (core_perf.empty() || static_cast<double>(slowest) >= kHybridRatio * static_cast<double>(fastest)) return 0;
    int n = 0;
    for (const auto& [id, p] : core_perf) {
        if (static_cast<double>(p) >= kHybridRatio * static_cast<double>(fastest)) ++n;
    }
    return n;
}

int count_performance_cores_from_efficiency_classes(std::span<const uint8_t> classes) {
    if (classes.empty()) return 0;
    uint8_t min_eff = classes[0];
    uint8_t max_eff = classes[0];
    for (uint8_t e : classes) {
        min_eff = std::min(min_eff, e);
        max_eff = std::max(max_eff, e);
    }
    if (max_eff <= min_eff) return 0;
    int n = 0;
    for (uint8_t e : classes) {
        if (e == max_eff) ++n;
    }
    return n;
}

std::vector<LogicalCpu> read_sysfs_dir(const std::string& cpu_root) {
    std::vector<LogicalCpu> cpus;
    for (int i = 0;; ++i) {
        const std::string base = cpu_root + "/cpu" + std::to_string(i);
        long core = 0;
        if (!read_long(base + "/topology/core_id", core)) {
            if (std::ifstream(base + "/online").good() || i == 0) continue;  // an offline CPU has no topology
            break;
        }
        long package = 0;
        long perf = 0;
        read_long(base + "/topology/physical_package_id", package);
        if (!read_long(base + "/cpu_capacity", perf)) read_long(base + "/cpufreq/cpuinfo_max_freq", perf);
        cpus.push_back({static_cast<int>(package), static_cast<int>(core), perf});
    }
    return cpus;
}

int detect_performance_cores() {
#if defined(__linux__)
    return performance_cores(read_sysfs_dir("/sys/devices/system/cpu"));
#elif defined(__APPLE__)
    return detect_macos_performance_cores();
#elif defined(_WIN32)
    return detect_windows_performance_cores();
#else
    return 0;
#endif
}

}  // namespace tona::core_layout
