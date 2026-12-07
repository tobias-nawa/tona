// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which machines get the adaptive wait of the CPU expert threads (#100): only CPU classes with a measurement (passive,
// spin and adaptive, without load and with the load arms). Every other machine, and every machine on battery, parks
// (the passive wait). The classes are data; each row names the measurement it rests on.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>

namespace tona::cpu {

struct CpuId {
    std::string vendor;   // CPUID vendor string, empty when unknown (not x86)
    int family = 0;       // display family
    int model = 0;        // display model
    int cores = 0;        // physical cores
    bool hybrid = false;  // performance and efficiency cores
};

struct WaitClass {
    const char* name;
    const char* vendor;
    int family;
    int model_lo, model_hi;
    int cores_lo, cores_hi;
    bool hybrid;
    const char* measurement;  // the file that holds passive, spin and adaptive for this class
};

// Add a row only together with its measurement file. Not yet measured: Zen 5 desktop (16 cores), Intel hybrid,
// Apple M, 6 to 8 cores, a laptop on battery (which parks whatever the class).
inline constexpr WaitClass kWaitClasses[] = {
    {"AMD Zen 2 server, 32 to 128 cores", "AuthenticAMD", 0x17, 0x30, 0x3f, 32, 128, false,
     "research/measurements/2026-11-30-adaptive-spin-5060ti.md"},
};

inline const WaitClass* find_wait_class(const CpuId& id) {
    for (const WaitClass& c : kWaitClasses)
        if (id.vendor == c.vendor && id.family == c.family && id.model >= c.model_lo && id.model <= c.model_hi &&
            id.cores >= c.cores_lo && id.cores <= c.cores_hi && id.hybrid == c.hybrid)
            return &c;
    return nullptr;
}

// True: the pool may spin by budget; false: it parks
inline bool adaptive_wait_allowed(const CpuId& id, bool on_battery) {
    return !on_battery && find_wait_class(id) != nullptr;
}

CpuId detect_cpu_id();  // cpu/wait_class.cpp
bool on_battery();      // Linux power_supply, Windows power status; false when unknown

}  // namespace tona::cpu
