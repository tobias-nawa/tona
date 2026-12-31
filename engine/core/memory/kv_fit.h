// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The context a card holds once everything but the KV rows is allocated: the weights, the experts, the drafter, the
// state and the work buffers come first, the free memory is measured, and the rows get what is left above the reserve.
// One function and one log line for the HIP and CUDA backends, so the plan, the card and the log agree.
#pragma once

#include <algorithm>
#include <cstdint>
#include <format>
#include <string>

namespace tona::backend {

struct KvFit {
    int64_t rows = 0;      // positions the card holds, at most the planned ones
    bool limited = false;  // fewer than planned
};

// `free_bytes` is the free memory measured after the allocations (less what is still to load), `bytes_per_pos` the
// whole row (main model plus drafter). A card with no room gives 0 rows.
inline KvFit kv_rows_that_fit(int64_t planned_rows, int64_t free_bytes, int64_t reserve_bytes, int64_t bytes_per_pos) {
    if (planned_rows <= 0 || bytes_per_pos <= 0) return {std::max<int64_t>(0, planned_rows), false};
    const int64_t room = std::max<int64_t>(0, free_bytes - reserve_bytes);
    const int64_t rows = std::min(planned_rows, room / bytes_per_pos);
    return {rows, rows < planned_rows};
}

inline std::string kv_fit_log_line(const char* backend, const KvFit& fit, int64_t planned_rows, int64_t free_bytes,
                                   int64_t reserve_bytes, int64_t kv_bytes) {
    constexpr int64_t kMiB = 1ll << 20;
    std::string s = std::format(
        "{}: KV cache {} positions ({} planned), {} MiB; {} MiB free after the weights and "
        "buffers, {} MiB reserve kept",
        backend, fit.rows, planned_rows, kv_bytes / kMiB, free_bytes / kMiB, reserve_bytes / kMiB);
    if (fit.limited) s += ": the card holds fewer positions than planned";
    return s;
}

}  // namespace tona::backend
