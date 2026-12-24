// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The load line that sets the VRAM the plan counted against the VRAM the load allocated, and what the card has left
// before and after (host code, no CUDA: the callers read cudaMemGetInfo).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

#include "backends/cuda/plan.h"

namespace tona::cuda {

struct VramAudit {
    const char* family = "";
    size_t free_before = 0;  // cudaMemGetInfo when the plan read the card (the context exists by then)
    size_t free_after = 0;   // cudaMemGetInfo after the model is loaded
    size_t weights = 0;      // allocated: weights with their expert slots
    size_t run = 0;          // allocated: runner (scratch, caches now, MTP)
    size_t prefill = 0;      // allocated: prefill pool (0 when it is borrowed from expert slots)
    size_t cache_whole = 0;  // planned: the VRAM cache of all sequences once it has grown to its plan
    size_t cache_now = 0;    // allocated now (a cache that grows in steps: less than cache_whole)
};

inline double mib(size_t bytes) { return static_cast<double>(bytes) / 1048576.0; }

// planned = fixed + experts (the plan counts the whole cache); allocated = weights + run + prefill; free once the
// cache is whole = free after the load less the cache that has yet to grow
inline std::string vram_audit_text(const OffloadPlan& op, size_t reserve, const VramAudit& a) {
    const size_t planned = op.fixed_vram_bytes + op.expert_vram_bytes;
    const size_t allocated = a.weights + a.run + a.prefill;
    const size_t grows = a.cache_whole > a.cache_now ? a.cache_whole - a.cache_now : 0;
    const double whole_free = mib(a.free_after) - mib(grows);
    char b[640];
    std::snprintf(b, sizeof b,
                  "VRAM plan (%s): planned %.0f MiB (fixed %.0f with the cache whole %.0f, experts %.0f), allocated "
                  "%.0f MiB (weights %.0f, run %.0f, prefill %.0f), difference %+.0f MiB; free %.0f MiB before, %.0f "
                  "after the load, %.0f once the cache is whole (reserve %.0f MiB)",
                  a.family, mib(planned), mib(op.fixed_vram_bytes), mib(a.cache_whole), mib(op.expert_vram_bytes),
                  mib(allocated), mib(a.weights), mib(a.run), mib(a.prefill),
                  mib(allocated) + mib(grows) - mib(planned), mib(a.free_before), mib(a.free_after), whole_free,
                  mib(reserve));
    return b;
}

}  // namespace tona::cuda
