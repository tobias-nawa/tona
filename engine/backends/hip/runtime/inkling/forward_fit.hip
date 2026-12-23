// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling forward pass: the size of the caches from the memory the card has left after the weights are loaded.
#include <algorithm>
#include <cstdio>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/platform/vram_sysfs.h"
#include "backends/hip/runtime/inkling/dspark.h"
#include "backends/hip/runtime/inkling/forward.h"
#include "base/env.h"
#include "core/memory/kv_fit.h"

namespace tona::gpu::inkling {

// What all programs hold on the card at a step of the load: probe, weights, buffers (fit) tell where the memory goes
void Forward::log_vram_reading(const char* when) const {
    std::fprintf(stderr, "VRAM: all programs hold %.0f MiB after %s\n", (double)vram_info_sysfs().used / 1048576.0,
                 when);
}

// The context the card holds right now: the free memory (every program counted, platform/vram_sysfs.h) less the reserve
// less what is still to come (the rest of the fixed buffers, the drafter's weights and rings, its feature buffers),
// over the bytes one position takes in the main and the drafter cache. Never more than planned.
int64_t Forward::fit_context(const CtxLimit& lim, const Gguf* drafter) const {
    if (lim.reserve_bytes <= 0) return lim.planned;
    log_vram_reading("the buffers");
    const int64_t free_b = vram_info_sysfs().free;  // system view: the desktop's memory is not free
    const int64_t drafter_fixed = drafter ? (int64_t)DSpark::fixed_bytes(*drafter) : 0;
    const int64_t drafter_row = drafter ? DSpark::kv_bytes_per_position(*drafter) : 0;
    const int64_t feat = drafter ? (int64_t)(DSpark::kTargets * (size_t)chunk_ + 1) * (int64_t)h_.d * 4 : 0;
    const int64_t later = std::max<int64_t>(0, fixed_bytes(m_, chunk_) - (int64_t)vram_) + drafter_fixed + feat;
    const int64_t row = bytes_per_position(m_) + drafter_row;
    const backend::KvFit fit = backend::kv_rows_that_fit(lim.planned, free_b - later, lim.reserve_bytes, row);
    std::fprintf(
        stderr, "%s\n",
        backend::kv_fit_log_line("inkling", fit, lim.planned, free_b - later, lim.reserve_bytes, fit.rows * row)
            .c_str());
    // the plan counted the card before the loads: a larger gap than one 2 MiB piece per layer means it missed memory
    if (lim.planned - fit.rows > 0 && (lim.planned - fit.rows) * row > (int64_t)h_.n_layer * (2ll << 20))
        std::fprintf(stderr, "VRAM: the fit lowered the context by %lld positions (%.0f MiB) below the plan\n",
                     (long long)(lim.planned - fit.rows), (double)(lim.planned - fit.rows) * (double)row / 1048576.0);
    return fit.rows;
}

}  // namespace tona::gpu::inkling
