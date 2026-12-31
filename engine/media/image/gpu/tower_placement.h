// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where the weights of a GPU tower encoder (HIP and CUDA) sit between two images.
#pragma once

namespace tona::vision {

enum class TowerPlacement {
    Resident,  // all weights in VRAM from construction on
    Streamed,  // one layer at a time from host memory into a staging buffer (the VRAM stays free between images)
};

}  // namespace tona::vision
