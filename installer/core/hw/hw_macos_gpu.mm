// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The one Metal call of the installer: the default device's recommended working set (Apple documents
// MTLCreateSystemDefaultDevice and MTLDevice.recommendedMaxWorkingSetSize; a command-line program links Core Graphics
// for the default device on macOS). The engine reads the same value at its start (backends/metal/arena.mm).
#include "core/hw/hw_macos_gpu.h"

#import <Metal/Metal.h>

namespace tona::install {

int64_t metal_working_set_bytes() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        return device ? static_cast<int64_t>(device.recommendedMaxWorkingSetSize) : 0;
    }
}

}  // namespace tona::install
