// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Runtime statistics counters populated by model backends (cache hits/misses, CPU offload, prefetch, MTP, OEA, NaNs).
#pragma once

#include <cstdint>

namespace tona::backend {

// Counters; every backend fills what it has (the rest stay 0)
struct Stats {
    int64_t expert_hits = 0, expert_misses = 0;
    int64_t early_hits = 0, early_misses = 0;  // of those, in the first 10 passes after a prefill (extra slots refill)
    double upload_bytes = 0;
    int64_t launches = 0;
    int64_t yields = 0;  // kernel pauses because the CPU took too long (then restart from that step)
    double read_s = 0, wait_s = 0, select_s = 0;  // CPU: read misses; wait for the router message; selection
    int64_t cpu_experts = 0, fills = 0, gpu_direct = 0,
            dropped =
                0;  // experts computed by the CPU (counted per pass and layer); refilled; dropped (TONA_MISS_DROP)
    double cpu_s = 0, fill_s = 0;                                     // CPU: compute experts; read for refilling
    int64_t prefetched = 0, prefetch_used = 0, prefetch_checked = 0;  // prefetched; of those used; checked
    int64_t prefetch_waits = 0, prefetch_slow_waits = 0;              // settle waits; of those over 50 ms
    double prefetch_wait_s = 0;                                       // CPU: wait for prefetching
    int64_t mtp_passes = 0, mtp_stale = 0;  // MTP passes; entries without a known h (computed with 0)
    int64_t mtp_dyn = 0;                    // rows loaded into the truncated head on demand
    double mtp_pf_s = 0;                    // prefill: MTP entries of the prompt
    int64_t multi_passes = 0;               // passes over several sequences
    int64_t mtp_multi = 0,
            mtp_multi_diff = 0;  // MTP steps of several sequences; of those different from running alone (check mode)
    // Union of the experts per layer in passes with several tokens (sum, count), split by sequences
    double uni_single = 0, uni_multi = 0;
    int64_t uni_single_n = 0, uni_multi_n = 0;
    int64_t oea_swapped = 0, oea_short = 0;  // OEA: experts beyond the own top-k taken; slots left empty
    // TONA_TOKHIST: union experts of single-sequence passes by pass width and by number of tokens using them
    int64_t tokhist[9][9] = {};
    int64_t ram_released_layers = 0,
            ram_regrown_layers = 0;  // pinned expert layers given back to the system; taken again
    int64_t ram_released_bytes = 0;  // pinned bytes given back so far (sum)
    int64_t nan_rows = 0;            // tokens whose router logits held a NaN or inf (decode selection)
    bool nan_reported = false;       // the warning of this request has been printed
};

}  // namespace tona::backend
