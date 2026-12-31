// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The GPU working set of the Mac as Metal reports it (hw_macos_gpu.mm).
#pragma once

#include <cstdint>

namespace tona::install {

// MTLDevice.recommendedMaxWorkingSetSize of the system's default Metal device, in bytes: how much memory the GPU may
// hold without affecting its speed. 0 where there is no Metal device or the call is not available (not macOS).
int64_t metal_working_set_bytes();

}  // namespace tona::install
