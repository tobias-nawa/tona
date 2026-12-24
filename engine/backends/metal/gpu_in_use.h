// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The GPU memory all programs hold now: "In use system memory" of the IOAccelerator's PerformanceStatistics (the
// numbers Activity Monitor's GPU memory reads), summed over the accelerators. -1 when the registry does not say.
// Read before anything of ours is loaded it is what the others hold (core/memory/unified_pool.h).
#pragma once

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>

#include <algorithm>
#include <cstdint>

namespace tona::metal {

inline int64_t gpu_in_use_bytes() {
    io_iterator_t it = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &it) != KERN_SUCCESS)
        return -1;
    int64_t total = -1;
    for (io_object_t o = IOIteratorNext(it); o != 0; o = IOIteratorNext(it)) {
        CFMutableDictionaryRef props = nullptr;
        if (IORegistryEntryCreateCFProperties(o, &props, kCFAllocatorDefault, 0) == KERN_SUCCESS && props) {
            const auto stats = (CFDictionaryRef)CFDictionaryGetValue(props, CFSTR("PerformanceStatistics"));
            const auto n = stats && CFGetTypeID(stats) == CFDictionaryGetTypeID()
                               ? (CFNumberRef)CFDictionaryGetValue(stats, CFSTR("In use system memory"))
                               : nullptr;
            int64_t v = 0;
            if (n && CFGetTypeID(n) == CFNumberGetTypeID() && CFNumberGetValue(n, kCFNumberSInt64Type, &v))
                total = std::max<int64_t>(total, 0) + v;
            CFRelease(props);
        }
        IOObjectRelease(o);
    }
    IOObjectRelease(it);
    return total;
}

}  // namespace tona::metal
#endif
