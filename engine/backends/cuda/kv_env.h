// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The settings of the KV split from the environment, and the load line that reports it (kv_plan.h).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "backends/cuda/device.h"
#include "backends/cuda/kv_plan.h"
#include "base/env.h"

namespace tona::cuda {

// TONA_KV_SPLIT=0 never splits, =1 splits at every context, otherwise (auto) only a context that does not fit VRAM;
// TONA_KV_VRAM_GB sets the VRAM of the cache. An integrated GPU shares its memory with the host: nothing to split.
inline KvPlanOptions kv_options_from_env(const DeviceInfo& dev) {
    KvPlanOptions o;
    const int64_t mode = env::integer("TONA_KV_SPLIT", -1);
    o.mode = mode == 0 ? KvSplitMode::kOff : (mode == 1 ? KvSplitMode::kAlways : KvSplitMode::kAuto);
    o.vram_gb = env::number("TONA_KV_VRAM_GB", -1.0);
    if (dev.integrated) o.mode = KvSplitMode::kOff;
    return o;
}

// One line when the plan split the cache or cut the context; kv_row = bytes of one cell of all layers of one sequence
inline void log_kv_split(const OffloadPlan& op, int64_t asked, size_t kv_row) {
    if (op.kv_pinned_bytes == 0 && op.max_ctx == asked) return;
    const int64_t hot = std::min(op.kv_hot, op.max_ctx);
    std::fprintf(stderr,
                 "KV cache: %lld of %lld cells of every attention layer in VRAM (%.2f GB per sequence), the rest in "
                 "pinned RAM (%.2f GB)%s\n",
                 static_cast<long long>(hot), static_cast<long long>(op.max_ctx),
                 static_cast<double>(hot) * static_cast<double>(kv_row) / 1e9,
                 static_cast<double>(op.kv_pinned_bytes) / 1e9,
                 op.max_ctx < asked ? ", the context is cut to what the free RAM holds" : "");
}

}  // namespace tona::cuda
