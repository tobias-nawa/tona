// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Cores of different speed (Intel P and E cores, Apple M, Arm big.LITTLE): the expert team waits for its slowest member
// at every barrier, so the team is sized to the performance cores (#100).
#pragma once

#include <cstdint>
#include <span>
#include <string>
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
int performance_cores(std::span<const LogicalCpu> cpus);

// Physical cores of the fastest class from per-core efficiency classes (Win32 PROCESSOR_RELATIONSHIP::EfficiencyClass,
// higher means faster); 0 when all cores share one class or the input is empty
int count_performance_cores_from_efficiency_classes(std::span<const uint8_t> classes);

// Reads Linux-style sysfs CPU topology and speed files under cpu_root (normally /sys/devices/system/cpu)
std::vector<LogicalCpu> read_sysfs_dir(const std::string& cpu_root);

// Performance cores of this machine, 0 when uniform or the layout cannot be read (Linux: sysfs; macOS:
// hw.nperflevels / hw.perflevel0.physicalcpu; Windows: GetLogicalProcessorInformationEx EfficiencyClass)
int detect_performance_cores();

}  // namespace tona::core_layout
