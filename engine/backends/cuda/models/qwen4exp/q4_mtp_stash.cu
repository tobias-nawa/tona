// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The MTP head in a stashed conversation: the planes of its KV rows, its indexer pool, the saved h, the saved raw rows
// of the open block and the tracker's integers.
#include <stdexcept>

#include "backends/cuda/models/qwen4exp/q4_mtp.h"

namespace tona::cuda {

std::vector<KvPlane> Q4MtpEngine::stash_planes(int slot, int64_t rows) const {
    const Q4MtpSlot& sl = slots_[slot];
    if (rows > sl.kv_cap) throw std::logic_error("CUDA q4 mtp: KV cache smaller than snapshot");
    std::vector<KvPlane> planes{{sl.kv_k.as<uint8_t>(), nullptr, layout_.kv_k_one(), SIZE_MAX}};
    if (layout_.kv_v_one() > 0) planes.push_back({sl.kv_v.as<uint8_t>(), nullptr, layout_.kv_v_one(), SIZE_MAX});
    return planes;
}

void Q4MtpEngine::stash_saved(int slot, uint8_t* dst, cudaStream_t st) const {
    const Q4MtpSlot& sl = slots_[slot];
    backend::put_head_saved(dst, {sl.trk.snap_valid, sl.trk.snap_hlast_pos});
    uint8_t* at = dst + 2 * sizeof(int64_t);
    cuda_check(cudaMemcpyAsync(at, sl.hlast_saved.raw(), sl.hlast_saved.bytes(), cudaMemcpyDeviceToHost, st),
               "q4 mtp stash saved h");
    at += sl.hlast_saved.bytes();
    cuda_check(cudaMemcpyAsync(at, sl.idx_raw_saved.raw(), sl.idx_raw_saved.bytes(), cudaMemcpyDeviceToHost, st),
               "q4 mtp stash saved raw rows");
}

void Q4MtpEngine::stash_pool(int slot, uint8_t* dst, size_t bytes, cudaStream_t st) const {
    if (bytes == 0) return;
    cuda_check(cudaMemcpyAsync(dst, slots_[slot].idx_pool.raw(), bytes, cudaMemcpyDeviceToHost, st),
               "q4 mtp stash pool");
}

void Q4MtpEngine::unstash_saved(int slot, const uint8_t* src, int64_t pos, cudaStream_t st) {
    Q4MtpSlot& sl = slots_[slot];
    const uint8_t* at = src + 2 * sizeof(int64_t);
    cuda_check(cudaMemcpyAsync(sl.hlast_saved.raw(), at, sl.hlast_saved.bytes(), cudaMemcpyHostToDevice, st),
               "q4 mtp unstash saved h");
    at += sl.hlast_saved.bytes();
    cuda_check(cudaMemcpyAsync(sl.idx_raw_saved.raw(), at, sl.idx_raw_saved.bytes(), cudaMemcpyHostToDevice, st),
               "q4 mtp unstash saved raw rows");
    sl.hout.zero(st);
    const backend::HeadSaved saved = backend::get_head_saved(src);
    sl.trk.on_unstash_with_head(pos, saved.valid, saved.hlast_pos);
    on_load(slot, pos, st);  // the live h and raw rows from the saved ones
}

void Q4MtpEngine::unstash_pool(int slot, const uint8_t* src, size_t bytes, cudaStream_t st) {
    if (bytes == 0) return;
    cuda_check(cudaMemcpyAsync(slots_[slot].idx_pool.raw(), src, bytes, cudaMemcpyHostToDevice, st),
               "q4 mtp unstash pool");
}

}  // namespace tona::cuda
