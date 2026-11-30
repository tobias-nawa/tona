// Cores of different speed (Intel P and E cores, Apple M, Arm big.LITTLE): the expert team waits for its slowest member
// at every barrier, so the team is sized to the performance cores (#100). Not measured on hybrid hardware yet.
#pragma once
#include <algorithm>
#include <fstream>
#include <string>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#include <map>
#include <utility>
#include <vector>

namespace tona::core_layout {

// One logical CPU: the physical core it belongs to and its speed (cpu_capacity, else the maximum frequency in kHz; 0
// when unknown)
struct LogicalCpu {
    int package = 0;
    int core = 0;
    long perf = 0;
};

// A core slower than this share of the fastest one makes the machine hybrid. Intel hybrid generations: E cores at 0.72
// to 0.78 of the P cores; turbo spread between equal cores: 0.92 and above.
inline constexpr double kHybridRatio = 0.85;

// Physical cores of the fastest class; 0 when the machine is not hybrid or the speeds are unknown
inline int performance_cores(const std::vector<LogicalCpu>& cpus) {
    std::map<std::pair<int, int>, long> core_perf;  // (package, core) -> the speed of its fastest logical CPU
    for (const LogicalCpu& c : cpus) {
        if (c.perf <= 0) return 0;
        long& p = core_perf[{c.package, c.core}];
        if (c.perf > p) p = c.perf;
    }
    long fastest = 0, slowest = 0;
    for (const auto& [id, p] : core_perf) {
        fastest = std::max(fastest, p);
        slowest = slowest == 0 ? p : std::min(slowest, p);
    }
    if (core_perf.empty() || static_cast<double>(slowest) >= kHybridRatio * static_cast<double>(fastest)) return 0;
    int n = 0;
    for (const auto& [id, p] : core_perf) n += static_cast<double>(p) >= kHybridRatio * static_cast<double>(fastest);
    return n;
}

namespace detail {
#if defined(__linux__)
inline bool read_long(const std::string& path, long& v) {
    std::ifstream f(path);
    return static_cast<bool>(f >> v);
}

inline std::vector<LogicalCpu> read_sysfs() {
    std::vector<LogicalCpu> cpus;
    for (int i = 0;; ++i) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(i);
        long core = 0;
        if (!read_long(base + "/topology/core_id", core)) {
            if (std::ifstream(base + "/online").good() || i == 0) continue;  // an offline CPU has no topology
            break;
        }
        long package = 0, perf = 0;
        read_long(base + "/topology/physical_package_id", package);
        if (!read_long(base + "/cpu_capacity", perf)) read_long(base + "/cpufreq/cpuinfo_max_freq", perf);
        cpus.push_back({static_cast<int>(package), static_cast<int>(core), perf});
    }
    return cpus;
}
#endif
}  // namespace detail

// Performance cores of this machine, 0 when it is not hybrid or the layout cannot be read (Linux: sysfs; macOS: the
// first performance level; Windows: not read yet, the machine counts as not hybrid)
inline int detect_performance_cores() {
#if defined(__linux__)
    return performance_cores(detail::read_sysfs());
#elif defined(__APPLE__)
    int levels = 0, perf = 0;
    size_t n = sizeof levels;
    if (sysctlbyname("hw.nperflevels", &levels, &n, nullptr, 0) != 0 || levels < 2) return 0;
    n = sizeof perf;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &n, nullptr, 0) != 0) return 0;
    return perf;
#else
    return 0;
#endif
}

}  // namespace tona::core_layout
