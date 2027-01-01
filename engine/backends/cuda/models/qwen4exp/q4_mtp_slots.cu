// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-conversation storage of the Coder MTP head: allocated when a slot is first used, freed when it is parked.
#include "backends/cuda/kernels/q4_ops.h"
#include "backends/cuda/kv/kv_realloc.h"
#include "backends/cuda/models/qwen4exp/q4_mtp.h"
#include "core/memory/kv_rows.h"

namespace tona::cuda {

size_t Q4MtpEngine::alloc_slot(int s, cudaStream_t st) {
    const size_t hcd = static_cast<size_t>(h_.n_hc) * h_.d;
    const int64_t cap = backend::kv_step_init(max_ctx_, kv_step_init_env());
    const size_t k_bytes = static_cast<size_t>(cap) * layout_.kv_k_one();  // int8 rows: K holds both, V has none
    const size_t v_bytes = static_cast<size_t>(cap) * layout_.kv_v_one();
    const size_t raw_bytes = kern::q4_mtp_idx_raw_bytes(static_cast<int>(h_.idx_block), backend::BMAX, h_.idx_dim);
    const size_t pool_bytes = static_cast<size_t>(
        tona::kvrows::indexer_pool_total(max_ctx_, static_cast<int>(h_.idx_block), static_cast<int>(h_.idx_dim)));
    Q4MtpSlot fresh;
    fresh.kv_cap = cap;
    fresh.kv_k.alloc(k_bytes);
    fresh.kv_v.alloc(v_bytes);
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
    return k_bytes + v_bytes + 2 * raw_bytes + pool_bytes + 3 * hcd * sizeof(float);
}

size_t Q4MtpEngine::kv_fits_bytes(int s, int64_t positions) const {
    const int64_t cap = slots_[s].kv_cap;
    const backend::KvGrowTerms t{cap, INT64_MAX,          max_ctx_,          kv_step_init_env(),
                                 1,   layout_.kv_k_one(), layout_.kv_v_one()};
    return backend::kv_grow_vram_bytes(t, positions) +
           (cap > 0 ? 0
                    : 2 * kern::q4_mtp_idx_raw_bytes(static_cast<int>(h_.idx_block), backend::BMAX, h_.idx_dim) +
                          static_cast<size_t>(tona::kvrows::indexer_pool_total(max_ctx_, static_cast<int>(h_.idx_block),
                                                                               static_cast<int>(h_.idx_dim))) +
                          3 * static_cast<size_t>(h_.n_hc) * h_.d * sizeof(float));
}

void Q4MtpEngine::ensure_kv(int s, int64_t needed_pos, cudaStream_t st) {
    Q4MtpSlot& sl = slots_[s];
    if (needed_pos <= sl.kv_cap) return;
    const int64_t new_cap = backend::kv_next_step(sl.kv_cap, needed_pos, max_ctx_, kv_step_init_env());
    if (new_cap <= sl.kv_cap) return;
    const size_t k_row = layout_.kv_k_one(), v_row = layout_.kv_v_one();
    free_graphs(s);  // the captured graphs hold the old pointers, and a failed growth may have moved one plane
    grow_kv_pair(
        sl.kv_k, sl.kv_v,
        KvPairSpec{static_cast<size_t>(new_cap) * k_row, static_cast<size_t>(sl.kv_cap) * k_row,
                   static_cast<size_t>(new_cap) * v_row, static_cast<size_t>(sl.kv_cap) * v_row},
        [](size_t bytes) { return DevBuf(bytes); },
        [st](DevBuf& dst, const DevBuf& src, size_t bytes) {
            cuda_check(cudaMemcpyAsync(dst.raw(), src.raw(), bytes, cudaMemcpyDeviceToDevice, st), "grow q4 mtp kv");
            cuda_check(cudaStreamSynchronize(st), "grow q4 mtp kv sync");
        });
    sl.kv_cap = new_cap;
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
