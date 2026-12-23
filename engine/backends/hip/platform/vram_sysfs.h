// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The memory of the card as the system counts it. hipMemGetInfo counts only this process, so the desktop and other
// programs are missing from its free figure (measured: 1,123 MiB held by the desktop, hipMemGetInfo free = total - 68
// MiB); the amdgpu counters include them. The result is the smaller of the two free figures. On Windows the
// figure of all processes is the adapter performance counter (base/vram_win32.h), found by the LUID of the device;
// when it is unknown, hipMemGetInfo's figures stand.
#pragma once

#include <cstdint>

namespace tona::gpu {

struct VramSysfs {
    int64_t total = 0;
    int64_t used = 0;
    int64_t free = 0;
};
VramSysfs vram_info_sysfs();
int64_t vram_free_sysfs();

}  // namespace tona::gpu
