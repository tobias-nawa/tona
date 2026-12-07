// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/system_status.h"

#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>

#if defined(__APPLE__)
#include <sys/sysctl.h>

#include "base/mem_macos.h"
#elif defined(_WIN32)
#include <windows.h>
#endif

namespace tona::server {

namespace {

// Number from a sysfs file (-1: missing)
double read_num(const std::string& path) {
    std::ifstream f(path);
    std::string text;
    if (!std::getline(f, text) || text.empty()) return -1;
    char* end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    return end == text.c_str() ? -1 : v;
}

std::string gpu_device() {
#if defined(__linux__)
    std::string best;
    double most = 0;
    for (int i = 0; i < 8; i++) {
        const std::string d = std::format("/sys/class/drm/card{}/device", i);
        if (const double v = read_num(d + "/mem_info_vram_total"); v > most) most = v, best = d;
    }
    return best;
#else
    return {};
#endif
}

std::string hwmon_dir(const std::string& dev) {
    if (dev.empty()) return {};
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dev + "/hwmon", ec)) return e.path().string();
    return std::string();
}

#if defined(__APPLE__)
// Installed RAM and what can be taken without paging out (the arena's measure), in bytes. macOS has no /proc/meminfo
void read_ram(double& total, double& avail) {
    uint64_t ram = 0;
    size_t len = sizeof ram;
    total = sysctlbyname("hw.memsize", &ram, &len, nullptr, 0) == 0 ? static_cast<double>(ram) : 0;
    avail = backend::macos::available_bytes();
}
#elif defined(_WIN32)
void read_ram(double& total, double& avail) {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) {
        total = static_cast<double>(ms.ullTotalPhys);
        avail = static_cast<double>(ms.ullAvailPhys);
    } else {
        total = avail = 0;
    }
}
#else
// MemTotal and MemAvailable from /proc/meminfo, in bytes
void read_ram(double& total, double& avail) {
    total = avail = 0;
    std::ifstream f("/proc/meminfo");
    std::string key, unit;
    long long v = 0;
    while (f >> key >> v) {
        std::getline(f, unit);  // rest of the line ("kB")
        if (key == "MemTotal:") total = v * 1024.0;
        if (key == "MemAvailable:") avail = v * 1024.0;
    }
}
#endif

}  // namespace

json system_status() {
    static const std::string dev = gpu_device();
    static const std::string hw = hwmon_dir(dev);
    const bool has_amd = !dev.empty();
    const bool has_hw = !hw.empty();
    json g = {{"vram_used", has_amd ? read_num(dev + "/mem_info_vram_used") : -1.0},
              {"vram_total", has_amd ? read_num(dev + "/mem_info_vram_total") : -1.0},
              {"busy", has_amd ? read_num(dev + "/gpu_busy_percent") : -1.0},
              {"power_w", has_hw ? read_num(hw + "/power1_average") / 1e6 : -1e-6},
              {"power_cap_w", has_hw ? read_num(hw + "/power1_cap") / 1e6 : -1e-6},
              {"sclk_mhz", has_hw ? read_num(hw + "/freq1_input") / 1e6 : -1e-6},
              {"temp_c", has_hw ? read_num(hw + "/temp1_input") / 1e3 : -1e-3},
              {"temp_junction_c", has_hw ? read_num(hw + "/temp2_input") / 1e3 : -1e-3}};
#if defined(__APPLE__)
    // One memory for CPU and GPU, and no sysfs: the fields above stay -1 (unknown) and the client shows the server's
    // share of the RAM instead of a graphics memory
    g["unified"] = true;
#endif
    double total = 0, avail = 0;
    read_ram(total, avail);
    return {{"gpu", g}, {"ram", {{"total", total}, {"available", avail}}}};
}

}  // namespace tona::server
