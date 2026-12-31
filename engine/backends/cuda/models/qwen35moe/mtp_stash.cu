// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The MTP head in a stashed conversation: the planes of its KV rows, the saved h and the tracker's integers.
#include <stdexcept>

#include "backends/cuda/mtp.h"

namespace tona::cuda {

std::vector<KvPlane> MtpEngine::stash_planes(int slot, int64_t rows) const {
    const MtpSlot& sl = slots_[slot];
    if (rows > sl.kv_cap) throw std::logic_error("CUDA mtp: KV cache smaller than snapshot");
    std::vector<KvPlane> planes{{sl.kv_k.as<uint8_t>(), nullptr, layout_.kv_k_one(), SIZE_MAX}};
    if (layout_.kv_v_one() > 0) planes.push_back({sl.kv_v.as<uint8_t>(), nullptr, layout_.kv_v_one(), SIZE_MAX});
    return planes;
}

void MtpEngine::stash_saved(int slot, uint8_t* dst, cudaStream_t st) const {
    const MtpSlot& sl = slots_[slot];
    backend::put_head_saved(dst, {sl.trk.snap_valid, sl.trk.snap_hlast_pos});
    cuda_check(cudaMemcpyAsync(dst + 2 * sizeof(int64_t), sl.hlast_saved.raw(), sl.hlast_saved.bytes(),
                               cudaMemcpyDeviceToHost, st),
               "mtp stash saved h");
}

void MtpEngine::unstash_saved(int slot, const uint8_t* src, int64_t pos, cudaStream_t st) {
    MtpSlot& sl = slots_[slot];
    cuda_check(cudaMemcpyAsync(sl.hlast_saved.raw(), src + 2 * sizeof(int64_t), sl.hlast_saved.bytes(),
                               cudaMemcpyHostToDevice, st),
               "mtp unstash saved h");
    sl.hout.zero(st);
    const backend::HeadSaved saved = backend::get_head_saved(src);
    sl.trk.on_unstash_with_head(pos, saved.valid, saved.hlast_pos);
    on_load(slot, pos, st);  // the live h from the saved one; the tracker's integers are the same as just set
}

}  // namespace tona::cuda
