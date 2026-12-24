// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-conversation storage of the Coder MTP head: allocated when a slot is first used, freed when it is parked.
#include "backends/cuda/kernels/q4_ops.h"
#include "backends/cuda/models/qwen4exp/q4_mtp.h"
#include "core/memory/kv_rows.h"

namespace tona::cuda {

size_t Q4MtpEngine::alloc_slot(int s, cudaStream_t st) {
    const size_t hcd = static_cast<size_t>(h_.n_hc) * h_.d;
    const size_t kv_bytes = static_cast<size_t>(max_ctx_) * layout_.kv_half_one;
    const size_t raw_bytes = kern::q4_mtp_idx_raw_bytes(static_cast<int>(h_.idx_block), backend::BMAX, h_.idx_dim);
    const size_t pool_bytes = static_cast<size_t>(
        tona::kvrows::indexer_pool_total(max_ctx_, static_cast<int>(h_.idx_block), static_cast<int>(h_.idx_dim)));
    Q4MtpSlot fresh;
    fresh.kv_k.alloc(kv_bytes);
    fresh.kv_v.alloc(kv_bytes);
    fresh.idx_raw.alloc(raw_bytes);
    fresh.idx_raw_saved.alloc(raw_bytes);
    fresh.idx_pool.alloc(pool_bytes);
    fresh.hlast.alloc(hcd * sizeof(float));
    fresh.hlast_saved.alloc(hcd * sizeof(float));
    fresh.hout.alloc(hcd * sizeof(float));
    fresh.idx_raw.zero(st), fresh.idx_raw_saved.zero(st);
    fresh.hlast.zero(st), fresh.hlast_saved.zero(st), fresh.hout.zero(st);
    slots_[s] = std::move(fresh);
    free_graphs(s);
    return 2 * kv_bytes + 2 * raw_bytes + pool_bytes + 3 * hcd * sizeof(float);
}

void Q4MtpEngine::free_graphs(int s) {
    step_graphs_[s].reset();
    for (int b = 0; b < backend::BMAX; ++b) fill_graphs_[static_cast<size_t>(s) * backend::BMAX + b].reset();
}

void Q4MtpEngine::free_slot(int s) {
    free_graphs(s);
    slots_[s] = Q4MtpSlot{};
}

}  // namespace tona::cuda
