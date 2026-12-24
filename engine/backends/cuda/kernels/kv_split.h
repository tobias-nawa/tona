// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// KV cache split by position: the first `hot` cells of a layer in VRAM, the rest in pinned host memory that the kernels
// read and write in place over PCIe (the CUDA side of core/memory/kv_place.h; HIP does the same with kv_row_at in
// backends/hip/kernels/fattn_tile.h). A cache that sits whole in VRAM passes cold = nullptr and hot = kKvAllHot, so
// the same kernels serve it and the branch below always takes the VRAM side.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tona::cuda::kern {

constexpr int64_t kKvAllHot = INT64_MAX;

// Address of `cell` in a K or V tensor of one layer; cell_elems = elements of one cell (n_kv * head_dim)
template <typename T>
__host__ __device__ __forceinline__ T* kv_cell_ptr(T* hot_base, T* cold_base, int64_t hot_cells, int64_t cell,
                                                   int64_t cell_elems) {
    return cell < hot_cells ? hot_base + cell * cell_elems : cold_base + (cell - hot_cells) * cell_elems;
}

// Read side of one K or V tensor: the two parts and the split point
struct KvView {
    const __half* hot;
    const __half* cold;
    int64_t hot_cells;
};

}  // namespace tona::cuda::kern
