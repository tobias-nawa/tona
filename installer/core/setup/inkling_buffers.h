// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The device buffers of Inkling's start that do not grow with the context, as the HIP and Metal planners count them
#pragma once

#include <cstdint>

#include "core/setup/inkling_geometry.h"

namespace tona::install {

int64_t drafter_bytes(const InklingFiles& f, bool unified, double vram_gb, int64_t wanted);
int64_t fixed_buffer_bytes(const InklingFiles& f, bool unified, double vram_gb);
int64_t drafter_row_bytes(const InklingFiles& f, bool unified);

}  // namespace tona::install
