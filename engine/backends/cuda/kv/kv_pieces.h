// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// KV planes of a CUDA sequence for the saved conversation: one plane is the rows of one K or V tensor (or one int8
// layer row) of one layer. stash(), unstash() and the pieces of a file written through a small buffer
// (Backend::stash_in_pieces) all copy a row range of a plane through the same two functions, so the bytes are one
// layout: plane after plane, each with one row per position (contract: core/backend_facets.h).
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kv/kv_plane_widths.h"

namespace tona::cuda {

// Rows [row0, row0 + rows) of the plane into dst / from src (host memory, pageable or a file mapping). The copies go
// through two pinned staging buffers and a stream: the CUDA documentation (API synchronization behavior) says a copy
// with pageable host memory is staged by the driver and may block the host, and only pinned memory overlaps, so the
// CPU reads one chunk of a file mapping while the copy engine moves the one before (a direct copy from a mapping is
// also the slow path on unified memory, device.h). The stream is idle when the call returns. Between passes only:
// nothing may write the rows meanwhile.
const uint8_t* kv_plane_read(const KvPlane& p, size_t row0, size_t rows, uint8_t* dst, cudaStream_t st);  // returns dst
void kv_plane_write(const KvPlane& p, size_t row0, size_t rows, const uint8_t* src, cudaStream_t st);

// Creates the two pinned staging buffers (2 x kStageChunkBytes of pinned host memory) and their events now. Without
// it the first saved conversation of a server pays the allocation and pinning (about 55 ms measured at 9.4K tokens),
// in the user's first switch. The buffers are host memory, so they are not part of the VRAM plan.
void kv_stage_warm();

// init_device() of a backend that saves conversations: the device, then the staging buffers
inline DeviceInfo init_device_for_kv() {
    DeviceInfo d = init_device();
    kv_stage_warm();
    return d;
}

// All planes with `rows` rows each, plane after plane (the layout of HostSnap::kv). The stash into RAM and the restore
// from RAM copy each plane straight (one copy per plane into its place in the buffer, as before the pieces): the host
// buffer is one allocation of the engine and nothing overlaps with it, so staging only adds a pass of the CPU over the
// bytes (about 13% more at 9.4K tokens, Inkling, measured). `mapped`: the rows are a read-only file mapping
// (HostSnap::kv_view); a direct copy from a mapping is the slow path (device.h), so those go through the staging.
void kv_planes_read(const std::vector<KvPlane>& planes, size_t rows, uint8_t* dst, cudaStream_t st);
void kv_planes_write(const std::vector<KvPlane>& planes, size_t rows, const uint8_t* src, cudaStream_t st, bool mapped);

// The planes of a sequence state with per-layer tensors kv_k / kv_v (DevBuf), optional cold parts kv_k_cold /
// kv_v_cold and the split point kv_hot (seq.h and the like), in the order of kv_layer_widths
template <class State, class KRow, class VRow>
std::vector<KvPlane> kv_planes_of(const State& s, size_t n_layers, KRow k_row, VRow v_row) {
    std::vector<KvPlane> v;
    const bool split = !s.kv_k_cold.empty();
    const size_t hot = split ? static_cast<size_t>(s.kv_hot) : SIZE_MAX;
    for (size_t i = 0; i < n_layers; ++i) {
        if (const size_t w = k_row(i))
            v.push_back(
                {s.kv_k[i].template as<uint8_t>(), split ? s.kv_k_cold[i].template as<uint8_t>() : nullptr, w, hot});
        if (const size_t w = v_row(i))
            v.push_back(
                {s.kv_v[i].template as<uint8_t>(), split ? s.kv_v_cold[i].template as<uint8_t>() : nullptr, w, hot});
    }
    return v;
}

}  // namespace tona::cuda
