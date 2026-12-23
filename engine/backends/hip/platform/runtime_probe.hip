// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>

#include "backends/hip/platform/runtime_probe.h"
#include "backends/hip/platform/vram_sysfs.h"

namespace tona::gpu {

namespace {
__global__ void k_touch() {}
}  // namespace

int64_t load_runtime_and_report() {
    const int64_t before = vram_info_sysfs().used;
    k_touch<<<1, 1>>>();
    (void)hipDeviceSynchronize();
    const int64_t after = vram_info_sysfs().used;
    const int64_t grew = std::max<int64_t>(0, after - before);
    std::fprintf(stderr, "VRAM: the runtime took %.0f MiB at its first launch (all programs hold %.0f MiB)\n",
                 (double)grew / 1048576.0, (double)after / 1048576.0);
    return grew;
}

}  // namespace tona::gpu
