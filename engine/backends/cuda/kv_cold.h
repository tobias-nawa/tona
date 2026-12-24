// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The cold part of a KV cache split by position (kv_plan.h, kernels/kv_split.h): mapped pinned host memory per
// attention layer, and the binding of its device address and the split point into the argument structs of the kernels.
// State is a sequence state with kv_k_cold, kv_v_cold (vectors of PinnedBuf) and kv_hot.
#pragma once
#include <cuda_fp16.h>

#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/device.h"

namespace tona::cuda {

template <class State>
__half* kv_cold_k(const State& s, uint32_t i) {
    return s.kv_k_cold.empty() ? nullptr : s.kv_k_cold[i].template dev_as<__half>();
}
template <class State>
__half* kv_cold_v(const State& s, uint32_t i) {
    return s.kv_v_cold.empty() ? nullptr : s.kv_v_cold[i].template dev_as<__half>();
}

// Sets the cold part and the split point of layer i in the argument structs of the attention kernels
template <class State, typename... Args>
void bind_kv_cold(const State& s, uint32_t i, Args&... args) {
    ((args.kv_k_cold = kv_cold_k(s, i), args.kv_v_cold = kv_cold_v(s, i),
      args.kv_hot = s.kv_k_cold.empty() ? INT64_MAX : s.kv_hot, args.kv_row8 = s.kv_row8_of(i)),
     ...);
}

// Allocates the cold cells of every layer at once (cells [kv_hot, max_ctx) of layer i are cell_bytes[i] each), so the
// base address stays fixed and the kernels and graphs keep their pointers. cudaHostAlloc commits the pages: the plan
// counted them against the free RAM.
inline void alloc_kv_cold_layers(std::vector<PinnedBuf>& k, std::vector<PinnedBuf>& v,
                                 const std::vector<size_t>& cell_bytes, const std::vector<size_t>& v_cell_bytes,
                                 int64_t cold_cells) {
    k.resize(cell_bytes.size());
    v.resize(cell_bytes.size());
    size_t total = 0;
    try {
        for (size_t i = 0; i < cell_bytes.size(); ++i) {
            const size_t kb = static_cast<size_t>(cold_cells) * cell_bytes[i];
            const size_t vb = static_cast<size_t>(cold_cells) * v_cell_bytes[i];
            k[i].alloc_mapped(kb);
            v[i].alloc_mapped(vb);  // int8 rows: V has no bytes, the row of the K tensor holds both
            total += kb + vb;
        }
    } catch (const std::exception& e) {
        throw std::runtime_error("CUDA backend: cannot pin the host memory for the part of the KV cache beyond VRAM (" +
                                 std::string(e.what()) + ", " + std::to_string(total >> 20) + " MiB pinned before)");
    }
}

inline size_t kv_cold_total(const std::vector<PinnedBuf>& k, const std::vector<PinnedBuf>& v) {
    size_t n = 0;
    for (const PinnedBuf& b : k) n += b.bytes();
    for (const PinnedBuf& b : v) n += b.bytes();
    return n;
}

}  // namespace tona::cuda
