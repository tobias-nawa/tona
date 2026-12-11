// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared Metal backend entry points: device probe and supported quant set.
#import <Metal/Metal.h>

#include <set>
#include <string>

#include "backends/metal/metal.h"
#include "backends/metal/weights.h"

namespace tona::metal {

bool probe(std::string& why) {
    @autoreleasepool {
        if (MTLCreateSystemDefaultDevice()) return true;
    }
    why = "no Metal device";
    return false;
}

std::set<uint32_t> weight_types() {
    std::set<uint32_t> out;
    for (const auto& [type, name] : kernel_types()) out.insert(type);
    return out;
}

}  // namespace tona::metal
