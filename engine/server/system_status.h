// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GPU and RAM numbers for /status
#pragma once

#include "models/chat/chat.h"

namespace tona::server {

// The card with the most VRAM (the iGPU has 512 MiB); values from sysfs, because hipMemGetInfo does not see the
// desktop
json system_status();

}  // namespace tona::server
