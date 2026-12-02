#include "backends/metal/bandwidth.h"

#include <algorithm>
#include <chrono>
#include <vector>

namespace tona::metal {

double copy_bandwidth_gbs(Device& dev) {
    constexpr uint64_t FLOATS = 32ull << 20;  // 128 MB
    const Buf a = dev.floats(FLOATS), b = dev.floats(FLOATS);
    std::vector<double> gbs;
    for (int i = 0; i < 6; i++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [dev.queue() commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:a.b sourceOffset:0 toBuffer:b.b destinationOffset:0 size:FLOATS * 4];
            [blit endEncoding];
            const auto t0 = std::chrono::steady_clock::now();
            [cb commit];
            [cb waitUntilCompleted];
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (i > 0) gbs.push_back(2.0 * (double)FLOATS * 4 / s / 1e9);  // the first copy pays the pages
        }
    }
    std::sort(gbs.begin(), gbs.end());
    return gbs[gbs.size() / 2];
}

}  // namespace tona::metal
