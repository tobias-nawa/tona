// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Active HIP device properties (cached once per process): target arch name ("hip-<gcnArchName>") and CU count.
#pragma once

#include <hip/hip_runtime.h>

#include <string>

#include "backends/hip/platform/device_probe.h"

namespace tona::gpu {

inline const std::string& hip_arch_name() {
    static const std::string name = [] {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess)
            return std::string("hip");
        return format_hip_arch_name(prop.gcnArchName);
    }();
    return name;
}

inline int hip_mp_count() {
    static const int mps = [] {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess ||
            prop.multiProcessorCount <= 0)
            return 16;
        return prop.multiProcessorCount;
    }();
    return mps;
}

}  // namespace tona::gpu
