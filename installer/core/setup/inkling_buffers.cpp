// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/inkling_buffers.h"

#include "backends/metal/host_math.h"
#include "models/inkling/vram_geometry.h"

namespace tona::install {

namespace {
constexpr double GB = 1e9;
}

// The drafter's share of the load that does not grow with the planned context: its weights, rings and scratch. HIP
// charges its cache per planned position (drafter_row_bytes, like the main rows: backends/hip/runtime/inkling/
// backend.hip); Metal charges the whole cache for the requested context, and knows its scratch and feature buffer
// exactly, so the shared 32 MiB estimate gives way to the sum over their shapes.
int64_t drafter_bytes(const InklingFiles& f, bool unified, double vram_gb, int64_t wanted) {
    if (!unified)
        return inkling::dspark_fixed_bytes(f.drafter_weights, f.drafter_kv_heads, f.drafter_key_length,
                                           f.drafter_window, f.drafter_max_block);
    const int64_t n = inkling::dspark_estimate_bytes(f.drafter_weights, f.drafter_kv_heads, f.drafter_key_length,
                                                     f.drafter_window, f.drafter_max_block, wanted);
    const inkling::DsparkShape dr{f.drafter_ff, f.drafter_targets, f.drafter_kv_heads * f.drafter_key_length,
                                  f.drafter_key_length};
    const int chunk = tona::metal::metal_prefill_chunk(static_cast<uint64_t>(vram_gb * GB));
    return n - inkling::kDsparkScratchEstimate + inkling::metal_dspark_scratch_bytes(f.shape, dr, chunk);
}

// The work buffers, rings and states outside the global caches. Metal has its own, with the embedding table and the
// pass width the backend picks from the working set.
int64_t fixed_buffer_bytes(const InklingFiles& f, bool unified, double vram_gb) {
    if (!unified) return inkling::hip_fixed_buffer_bytes(f.shape, inkling::kHipPromptChunk);
    return inkling::metal_fixed_buffer_bytes(f.shape,
                                             tona::metal::metal_prefill_chunk(static_cast<uint64_t>(vram_gb * GB))) +
           static_cast<int64_t>(tona::metal::kDequantGemmLimitBytes);
}

int64_t drafter_row_bytes(const InklingFiles& f, bool unified) {
    return unified ? 0 : inkling::dspark_bytes_per_position(f.drafter_kv_heads, f.drafter_key_length);
}

}  // namespace tona::install
