// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The attention kernels' view of one layer's KV cache in either format: F16 (K and V tensors of [cell][n_kv][head_dim])
// or the shared int8 rows (models/kv_int8.h: one row per cell with K and V of every head and the f32 scales behind
// them, the row of the HIP cache). Both formats can be split by position (kv_split.h). The int8 row is read and
// written with the functions of models/kv_int8.h, the ones the CPU oracle calls, so a write and a read cannot round
// apart.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/kv_split.h"
#include "models/kv_int8.h"

namespace tona::cuda::kern {

struct KvRef {
    const __half* k;  // F16: K tensor; int8: the row buffer (V is inside the row)
    const __half* k_cold;
    const __half* v;  // F16 only
    const __half* v_cold;
    int64_t hot;
    int row8;  // bytes of an int8 row, 0 for F16
    int n_kv;
    int hd;

    __device__ __forceinline__ const uint8_t* row(int64_t cell) const {
        const auto* h = reinterpret_cast<const uint8_t*>(k);
        const auto* c = reinterpret_cast<const uint8_t*>(k_cold);
        return cell < hot ? h + cell * row8 : c + (cell - hot) * row8;
    }
    __device__ __forceinline__ const __half* f16(bool is_v, int64_t cell) const {
        const int64_t elems = static_cast<int64_t>(n_kv) * hd;
        return is_v ? kv_cell_ptr(v, v_cold, hot, cell, elems) : kv_cell_ptr(k, k_cold, hot, cell, elems);
    }

    // Values d0 .. d0 + 7 of the K or V vector of a head at a cell, as 8 halves (d0 a multiple of 8)
    __device__ __forceinline__ uint4 load8(bool is_v, int64_t cell, int head, int d0) const {
        if (row8 == 0) return *reinterpret_cast<const uint4*>(f16(is_v, cell) + static_cast<int64_t>(head) * hd + d0);
        const uint8_t* r = row(cell);
        const uint2 raw = *reinterpret_cast<const uint2*>(r + tona::kv8::vec_offset(hd, head, is_v) + d0);
        const float* scales = reinterpret_cast<const float*>(r + tona::kv8::scale_offset(n_kv, hd, head, is_v));
        const float scale = scales[d0 / tona::kv8::kGroup];
        uint4 out;
        auto* o = reinterpret_cast<__half2*>(&out);
        const auto* q = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            o[j] =
                __floats2half2_rn(tona::kv8::dequantize(q[2 * j], scale), tona::kv8::dequantize(q[2 * j + 1], scale));
        return out;
    }

    // Value d of the K or V vector of a head at a cell, as the CPU oracle reads it (a float; F16 widens exactly)
    __device__ __forceinline__ float load1(bool is_v, int64_t cell, int head, int d) const {
        if (row8 == 0) return __half2float(f16(is_v, cell)[static_cast<int64_t>(head) * hd + d]);
        return tona::kv8::read_value(row(cell), n_kv, hd, head, is_v, d);
    }
};

// The read view of an argument struct that carries kv_k, kv_v, kv_k_cold, kv_v_cold, kv_hot and kv_row8
template <class A>
__device__ __forceinline__ KvRef kv_ref_of(const A& a, int n_kv, int hd) {
    return {a.kv_k, a.kv_k_cold, a.kv_v, a.kv_v_cold, a.kv_hot, a.kv_row8, n_kv, hd};
}

// Write side: the row of a cell for the K and V of one head (int8 only)
struct KvRowOut {
    uint8_t* hot;
    uint8_t* cold;
    int64_t hot_cells;
    int row8;
    __device__ __forceinline__ uint8_t* row(int64_t cell) const {
        return cell < hot_cells ? hot + cell * row8 : cold + (cell - hot_cells) * row8;
    }
};

struct KvHead {
    int n_kv, hd, head;  // KV heads of the layer, values per head, the head written
};

// One thread per group of 32 values writes K (kx, already rotated) and V of one head into the row of a cell. Calls
// the quantizer of the CPU oracle for a group at a time, so the bytes equal the oracle's.
__device__ __forceinline__ void kv8_store_head(uint8_t* row, const float* kx, const float* vx, const KvHead& h,
                                               int group) {
    namespace q = tona::kv8;
    const int n_kv = h.n_kv, hd = h.hd, head = h.head;
    q::quantize_vec(kx + group * q::kGroup, q::kGroup,
                    reinterpret_cast<int8_t*>(row + q::vec_offset(hd, head, false)) + group * q::kGroup,
                    reinterpret_cast<float*>(row + q::scale_offset(n_kv, hd, head, false)) + group);
    q::quantize_vec(vx + group * q::kGroup, q::kGroup,
                    reinterpret_cast<int8_t*>(row + q::vec_offset(hd, head, true)) + group * q::kGroup,
                    reinterpret_cast<float*>(row + q::scale_offset(n_kv, hd, head, true)) + group);
}

}  // namespace tona::cuda::kern
