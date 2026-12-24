// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The CUDA side of start_outside.h: the key of this load, the subtraction from the free memory the plan reads, and the
// measurement and its line at the end of the load.
#pragma once

#include <cstdio>
#include <filesystem>
#include <string>

#include "backends/cuda/device.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/start_outside.h"
#include "backends/cuda/vram_audit.h"
#include "gguf/gguf.h"

namespace tona::cuda {

inline OutsideKey outside_key_for(const DeviceInfo& d, const Gguf& g, int seqs) {
    OutsideKey k;
    const std::filesystem::path first(g.file_path(0));
    std::error_code ec;
    k.model_file = first.filename().string();
    k.model_bytes = std::filesystem::file_size(first, ec);
    k.card = d.arch_name;
    k.card_total_mib = d.total_vram >> 20;
    int drv = 0;
    cudaDriverGetVersion(&drv);
    k.driver = drv;
#ifdef TONA_BUILD_VERSION
    k.engine = TONA_BUILD_VERSION;
#else
    k.engine = "dev";
#endif
    k.seqs = seqs;
    return k;
}

// Takes the stored outside bytes of an earlier start of this model on this card off the free memory the plan reads.
// A value above the reserve is ignored: the reserve holds what the load takes beyond the plan, so more than that
// means the file belongs to another state of the machine.
inline void apply_outside(OffloadLimits& lim, const OutsideKey& k) {
    const uint64_t v = outside_read(outside_store_dir(), k, lim.reserve_vram);
    if (v == 0) return;
    const size_t take = static_cast<size_t>(std::min<uint64_t>(v, lim.free_vram));
    lim.free_vram -= take;
    std::fprintf(stderr, "VRAM plan: %.0f MiB outside our buffers counted from an earlier start of this model\n",
                 mib(take));
}

// At the end of the load: stores what this load took outside the engine's buffers, bounded by the reserve plus the
// rounding sum of the live buffers, and says in one line when the load ended below the reserve (the first start of a
// model, before anything is stored)
inline void record_outside(const OutsideKey& k, const OffloadLimits& lim, const VramAudit& a) {
    const size_t allocated = a.weights + a.run + a.prefill;
    const size_t cache_to_grow = a.cache_whole > a.cache_now ? a.cache_whole - a.cache_now : 0;
    const size_t free_before = a.free_before, free_after = a.free_after;
    const uint64_t outside = outside_measured(free_before, free_after, allocated);
    const uint64_t bound = lim.reserve_vram + dev_round_loss().load();
    if (!outside_record(outside_store_dir(), k, outside, bound))
        std::fprintf(stderr, "VRAM plan: %.0f MiB outside our buffers not stored (above %.0f MiB or no folder)\n",
                     mib(outside), mib(bound));
    const size_t end_free = free_after > cache_to_grow ? free_after - cache_to_grow : 0;
    const uint64_t below = outside_below_reserve(end_free, lim.reserve_vram, a.in_reserve);
    if (below > 0)
        std::fprintf(stderr,
                     "VRAM plan: the load ends %.0f MiB below the reserve of %.0f MiB; %.0f MiB outside our buffers "
                     "are counted at the next start\n",
                     mib(below), mib(lim.reserve_vram - a.in_reserve), mib(outside));
}

}  // namespace tona::cuda
