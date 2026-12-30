// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The HIP side of core/memory/start_outside.h for Inkling: the hook that reads the card as the system sees it, and the
// key of this load. What the engine plans with is the card's free memory minus what an earlier start of this model on
// this card took outside its buffers (the unused ends of the arena blocks, kernel modules, driver bookkeeping); the
// constants of vram_constants.h stay the plan of the first start, before anything is stored.
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>

#include "backends/hip/platform/hip_device.h"
#include "backends/hip/platform/vram_sysfs.h"
#include "backends/hip/start_terms.h"
#include "core/memory/start_outside.h"
#include "gguf/gguf.h"
#include "models/inkling/vram_constants.h"

namespace tona::gpu::inkling {

inline backend::DeviceMemory card_memory_now() {
    const VramSysfs c = vram_info_sysfs();
    return {static_cast<size_t>(std::max<int64_t>(0, c.free)), static_cast<size_t>(std::max<int64_t>(0, c.total))};
}

// `with_drafter`: the drafter's buffers are part of the load, so a start with it is another key
inline backend::OutsideKey outside_key(const Gguf& g, int64_t total_vram, bool with_drafter) {
    backend::OutsideKey k;
    const std::filesystem::path first(g.file_path(0));
    std::error_code ec;
    k.model_file = first.filename().string() + (with_drafter ? "+drafter" : "");
    k.model_bytes = std::filesystem::file_size(first, ec);
    k.card = hip_arch_name();
    k.card_total_mib = static_cast<uint64_t>(total_vram) >> 20;
    int drv = 0;
    (void)hipDriverGetVersion(&drv);
    k.driver = drv;
#ifdef TONA_BUILD_VERSION
    k.engine = TONA_BUILD_VERSION;
#else
    k.engine = "dev";
#endif
    return k;
}

// The bytes of an earlier start taken off `free_vram`, with the line that says so; 0 when nothing is stored (the
// constants of vram_constants.h are the plan then)
inline uint64_t take_outside_off(const backend::OutsideKey& k, int64_t reserve, int64_t card_total,
                                 int64_t& free_vram) {
    const uint64_t stored =
        backend::outside_read(backend::outside_store_dir(), k, (uint64_t)std::max<int64_t>(0, reserve));
    // the setup counts hip_plan_shortfall_bytes beside the runtime for this load: a measure above that is not used
    const uint64_t outside =
        backend::outside_counted(stored, static_cast<uint64_t>(tona::backend::kHipLateRuntimeBytes +
                                                               tona::backend::hip_plan_shortfall_bytes(card_total)));
    if (outside == 0) return 0;
    free_vram -= std::min<int64_t>(static_cast<int64_t>(outside), free_vram);
    std::fprintf(stderr, "VRAM plan: %.0f MiB outside our buffers counted from an earlier start of this model\n",
                 static_cast<double>(outside) / 1048576.0);
    return outside;
}

// At the end of the load: stores what it took beyond the buffers the engine holds (the unused ends of the arena blocks
// among them) for the next start of this model on this card
inline void record_outside_of_load(const backend::LoadMeter& load, const backend::OutsideKey& k, size_t held,
                                   int64_t reserve) {
    const uint64_t outside = load.finish(held);
    if (backend::outside_record(backend::outside_store_dir(), k, outside, (uint64_t)std::max<int64_t>(0, reserve)))
        std::fprintf(stderr, "VRAM: the load took %.0f MiB outside our buffers\n",
                     static_cast<double>(outside) / 1048576.0);
}

}  // namespace tona::gpu::inkling
