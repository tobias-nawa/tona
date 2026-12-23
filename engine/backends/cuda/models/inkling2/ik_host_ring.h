// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The experts of a layer that do not fit in VRAM, copied once per visit of a wide pass into one of two device slots by
// a copy stream (the next visit's copy runs while the current one computes), so that the grouped GEMM reads device
// memory and not the mapped host block: mapped memory is not cached on the GPU, so every tile of the GEMM would fetch
// its expert again over the link (CUDA C++ Best Practices Guide, "Zero Copy": read mapped memory only once).
#pragma once

#include <array>
#include <map>
#include <utility>
#include <vector>

#include "backends/cuda/device.h"

namespace tona::cuda {

struct IkHostRing {
    std::array<DevBuf, 2> slot;
    CudaStream copy;
    std::array<CudaEvent, 2> copied, freed;  // slot s holds its layer's experts / its compute has finished
    CudaEvent fork, join;  // the copy stream joins the pass (and the graph capture of it) and leaves it
    std::map<std::pair<const void*, int>, DevBuf> tables;  // per (expert tensor, slot): pointers of all experts
    std::vector<int> slot_of;                              // per visit of the schedule: the slot of its copy, -1 none
    int seq = 0;                                           // copies queued in this pass: the slot alternates
    int cur = -1;                                          // the slot the visit in flight reads, -1: mapped reads
    bool on = false;                                       // this pass copies
};

}  // namespace tona::cuda
