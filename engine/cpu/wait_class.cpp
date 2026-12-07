// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "cpu/wait_class.h"

#include <fstream>
#include <thread>

#include "base/runtime_env.h"

#if defined(__x86_64__) && !defined(_MSC_VER)
#include <cpuid.h>
#endif
#if defined(__linux__)
#include <dirent.h>
#endif
#if defined(_WIN32)
#include <windows.h>
#endif

namespace tona::cpu {

CpuId detect_cpu_id() {
    CpuId id;
    id.cores = runtime_env::detect_physical_cores();
#if defined(__x86_64__) && !defined(_MSC_VER)
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(0, &a, &b, &c, &d)) return id;
    char v[13] = {};
    std::memcpy(v, &b, 4), std::memcpy(v + 4, &d, 4), std::memcpy(v + 8, &c, 4);
    id.vendor = v;
    const unsigned max_leaf = a;
    if (__get_cpuid(1, &a, &b, &c, &d)) {
        const int fam = static_cast<int>((a >> 8) & 0xf), ext_fam = static_cast<int>((a >> 20) & 0xff);
        const int mod = static_cast<int>((a >> 4) & 0xf), ext_mod = static_cast<int>((a >> 16) & 0xf);
        id.family = fam == 0xf ? fam + ext_fam : fam;
        id.model = (fam == 0x6 || fam == 0xf) ? (ext_mod << 4) | mod : mod;
    }
    if (max_leaf >= 7) {
        __cpuid_count(7, 0, a, b, c, d);
        id.hybrid = ((d >> 15) & 1) != 0;  // CPUID.7.0:EDX[15]
    }
#endif
    return id;
}

bool on_battery() {
#if defined(__linux__)
    DIR* dir = opendir("/sys/class/power_supply");
    if (!dir) return false;
    bool battery = false, ac_online = false;
    while (const dirent* e = readdir(dir)) {
        if (e->d_name[0] == '.') continue;
        const std::string base = std::string("/sys/class/power_supply/") + e->d_name;
        std::string type, status;
        std::ifstream(base + "/type") >> type;
        if (type == "Battery") {
            std::ifstream(base + "/status") >> status;
            battery = battery || status == "Discharging";
        } else if (type == "Mains" || type == "USB") {
            int online = 0;
            std::ifstream(base + "/online") >> online;
            ac_online = ac_online || online == 1;
        }
    }
    closedir(dir);
    return battery && !ac_online;
#elif defined(_WIN32)
    SYSTEM_POWER_STATUS s{};
    return GetSystemPowerStatus(&s) && s.ACLineStatus == 0;
#else
    return false;
#endif
}

}  // namespace tona::cpu
