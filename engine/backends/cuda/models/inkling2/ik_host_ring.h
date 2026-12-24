// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The experts of a layer that do not fit in VRAM, copied once per visit of a wide pass into one of two device slots by
// a copy stream (the next copy runs while the current one computes), so that the grouped GEMM reads device memory and
// not the mapped host block: mapped memory is not cached on the GPU, so every tile of the GEMM would fetch its expert
// again over the link (CUDA C++ Best Practices Guide, "Zero Copy": read mapped memory only once).
//
// A copy unit is one tensor (gate or down) of one visit, in parts of at most `part_experts` experts; the GEMM of a
// part runs while the next part arrives, so a slot holds a part and not a whole layer.
#pragma once

#include <array>
#include <climits>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

#include "backends/cuda/device.h"

namespace tona::cuda {

struct IkRingUnit {
    uint32_t visit = 0;
    bool down = false;
    int lo = 0, hi = 0;  // the experts [lo, hi) of the layer, all of them in host memory
};

struct IkHostRing {
    std::array<DevBuf, 2> slot;
    CudaStream copy;
    std::array<CudaEvent, 2> copied, freed;  // slot s holds its part / its compute has finished
    CudaEvent fork, join;  // the copy stream joins the pass (and the graph capture of it) and leaves it
    DevBuf table_mem;      // the tables below in one allocation (a device malloc each would round
                           // every table up to its allocation granule)
    std::map<std::tuple<const void*, int, int>, size_t> tables;  // (tensor, first expert, slot): byte offset
    size_t tables_used = 0;
    std::vector<IkRingUnit> units;  // all parts of a pass, in the order they are used
    std::vector<int> first_unit;    // per visit of the schedule: its first unit, -1 none
    size_t part_experts = 0;        // experts in a slot
    int min_tokens = INT_MAX;       // the pass width from which the ring pays (host_ring.h)
    bool planned = false;           // ring_plan has run
    int cur = -1;                   // the first unit of the visit in flight, -1: mapped reads
    bool on = false;                // this pass copies
};

}  // namespace tona::cuda
