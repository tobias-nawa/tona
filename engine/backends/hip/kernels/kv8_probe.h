// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host side of the 4-bit KV probe (models/kv_probe.h): the level counts the write kernels of one layer take, and the
// per-position table of the RANGES arm. Debug code, off unless TONA_KV8_PROBE is set.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "backends/hip/kernels/kv8_store.h"
#include "models/kv_probe.h"

namespace tona::gpu {

// The device table of the RANGES arm: one byte per position, 1 inside a range. One per process (the probe runs one
// engine), grown when a larger context asks for it.
inline const uint8_t* kv8_probe_table(int64_t max_ctx) {
    const tona::kv8::Probe& p = tona::kv8::probe();
    if (!p.has_ranges) return nullptr;
    static uint8_t* table = nullptr;
    static int64_t size = 0;
    if (max_ctx > size) {
        std::vector<uint8_t> host((size_t)max_ctx, 0);
        for (const auto& r : p.ranges)
            for (int64_t i = std::max<int64_t>(0, r.first); i < std::min(r.second, max_ctx); i++) host[(size_t)i] = 1;
        if (table && hipFree(table) != hipSuccess) throw std::runtime_error("kv8 probe: hipFree failed");
        if (hipMalloc(&table, host.size()) != hipSuccess ||
            hipMemcpy(table, host.data(), host.size(), hipMemcpyHostToDevice) != hipSuccess)
            throw std::runtime_error("kv8 probe: cannot upload the range table");
        size = max_ctx;
    }
    return table;
}

// The level counts of the writes of one global layer (Inkling: the ordinal among the 8 global visits)
inline Kv8Levels kv8_levels_for(int layer, int64_t max_ctx) {
    const tona::kv8::Probe& p = tona::kv8::probe();
    Kv8Levels lv;
    lv.rot = p.rot;
    if (p.has_ranges) {
        lv.low = kv8_probe_table(max_ctx);
        lv.low_k = p.arm_levels(layer, false), lv.low_v = p.arm_levels(layer, true);
    } else {
        lv.k = p.arm_levels(layer, false), lv.v = p.arm_levels(layer, true);
    }
    return lv;
}

}  // namespace tona::gpu
