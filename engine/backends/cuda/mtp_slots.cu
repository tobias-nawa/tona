// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-conversation storage of the MTP head: allocated when a slot is first used, freed when it is parked.
#include "backends/cuda/mtp.h"

namespace tona::cuda {

size_t MtpEngine::alloc_slot(int s, cudaStream_t st) {
    const size_t d = h_.d;
    const size_t kv_bytes = static_cast<size_t>(max_ctx_) * layout_.kv_half_one;
    MtpSlot fresh;
    fresh.kv_k.alloc(kv_bytes);
    fresh.kv_v.alloc(kv_bytes);
    fresh.hlast.alloc(d * sizeof(float));
    fresh.hlast_saved.alloc(d * sizeof(float));
    fresh.hout.alloc(d * sizeof(float));
    fresh.hlast.zero(st);
    fresh.hlast_saved.zero(st);
    fresh.hout.zero(st);
    slots_[s] = std::move(fresh);
    step_graphs_[s].reset();
    for (int b = 0; b < backend::BMAX; ++b) fill_graphs_[static_cast<size_t>(s) * backend::BMAX + b].reset();
    return 2 * kv_bytes + 3 * d * sizeof(float);
}

void MtpEngine::free_slot(int s) {
    step_graphs_[s].reset();
    for (int b = 0; b < backend::BMAX; ++b) fill_graphs_[static_cast<size_t>(s) * backend::BMAX + b].reset();
    slots_[s] = MtpSlot{};
}

}  // namespace tona::cuda
