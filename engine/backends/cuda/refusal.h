// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The sentence a CUDA backend throws when the weights and the smallest context do not fit the card.
#pragma once

#include <cstdint>
#include <string>

#include "backends/cuda/device.h"
#include "core/memory/memory_refusal.h"

namespace tona::cuda {

// `fixed` is what the plan needs (weights, buffers, smallest context), `usable` what is left after the reserve.
inline std::string cuda_refusal_text(const char* model, size_t fixed, size_t usable, size_t reserve,
                                     const DeviceInfo& dev) {
    backend::MemoryRefusal r;
    r.model = model;
    r.needed_bytes = static_cast<int64_t>(fixed);
    r.reserve_bytes = static_cast<int64_t>(reserve);
    r.free_bytes = static_cast<int64_t>(usable + reserve);
    r.total_bytes = static_cast<int64_t>(dev.total_vram);
    r.held_by_others = dev.integrated ? -1 : r.total_bytes - static_cast<int64_t>(dev.free_vram);
    return backend::memory_refusal_text(r);
}

}  // namespace tona::cuda
