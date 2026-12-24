// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-conversation storage of the MTP head: allocated when a slot is first used, freed when it is parked.
#include "backends/cuda/kv_realloc.h"
#include "backends/cuda/mtp.h"

namespace tona::cuda {

size_t MtpEngine::alloc_slot(int s, cudaStream_t st) {
    const size_t d = h_.d;
    const int64_t cap = backend::kv_step_init(max_ctx_, kv_step_init_env());
    const size_t kv_bytes = static_cast<size_t>(cap) * layout_.kv_half_one;
    MtpSlot fresh;
    fresh.kv_cap = cap;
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

void MtpEngine::ensure_kv(int s, int64_t needed_pos, cudaStream_t st) {
    MtpSlot& sl = slots_[s];
    if (needed_pos <= sl.kv_cap) return;
    const int64_t new_cap = backend::kv_next_step(sl.kv_cap, needed_pos, max_ctx_, kv_step_init_env());
    if (new_cap <= sl.kv_cap) return;
    const size_t row = layout_.kv_half_one;
    step_graphs_[s].reset();  // the captured graphs hold the old pointers, and a failed growth may have moved one plane
    for (int b = 0; b < backend::BMAX; ++b) fill_graphs_[static_cast<size_t>(s) * backend::BMAX + b].reset();
    grow_kv_pair(
        sl.kv_k, sl.kv_v, KvPairSpec{static_cast<size_t>(new_cap) * row, static_cast<size_t>(sl.kv_cap) * row},
        [](size_t bytes) { return DevBuf(bytes); },
        [st](DevBuf& dst, const DevBuf& src, size_t bytes) {
            cuda_check(cudaMemcpyAsync(dst.raw(), src.raw(), bytes, cudaMemcpyDeviceToDevice, st), "grow mtp kv");
            cuda_check(cudaStreamSynchronize(st), "grow mtp kv sync");
        });
    sl.kv_cap = new_cap;
}

void MtpEngine::free_slot(int s) {
    step_graphs_[s].reset();
    for (int b = 0; b < backend::BMAX; ++b) fill_graphs_[static_cast<size_t>(s) * backend::BMAX + b].reset();
    slots_[s] = MtpSlot{};
}

}  // namespace tona::cuda
