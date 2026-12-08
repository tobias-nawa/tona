// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Cross-platform total host RAM query (Linux /proc/meminfo, macOS Mach host_info, Windows GlobalMemoryStatusEx).
#pragma once

#include <cstdint>

#if defined(__APPLE__)
#include "base/mem_macos.h"
#elif defined(_WIN32)
#include "base/mem_win32.h"
#else
#include <fstream>
#include <string>
#endif

namespace tona::base {

// Total physical host RAM in bytes, or 0 if the platform query fails.
inline uint64_t total_ram_bytes() {
#if defined(__APPLE__)
    const double bytes = tona::backend::macos::total_bytes();
    return bytes > 0.0 ? static_cast<uint64_t>(bytes) : 0;
#elif defined(_WIN32)
    const double bytes = tona::backend::win32::total_bytes();
    return bytes > 0.0 ? static_cast<uint64_t>(bytes) : 0;
#else
    std::ifstream in("/proc/meminfo");
    std::string key;
    uint64_t kib = 0;
    std::string unit;
    while (in >> key >> kib >> unit) {
        if (key == "MemTotal:") return kib * 1024ULL;
    }
    return 0;
#endif
}

}  // namespace tona::base
