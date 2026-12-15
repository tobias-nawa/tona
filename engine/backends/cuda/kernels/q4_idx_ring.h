// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host/device QSA indexer raw-key ring sizing and indexing helpers (no CUDA or model headers).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tona::cuda::kern {

#ifdef __CUDACC__
#define TONA_Q4_RING_HD __host__ __device__
#else
#define TONA_Q4_RING_HD
#endif

// Minimum MTP raw-key ring capacity (matches HIP MEGA_RAW_RING = 16).
constexpr int kQ4MtpIdxRingMin = 16;

// Maximum QSA indexer dimension supported by k_qsa_idx_* shared memory s_x[256] and ws[8] (8 warps = 256 threads).
constexpr int kQ4QsaIdxMaxDim = 256;

// Warp-aligned launch block size in [32, 256] so blockDim.x is always a multiple of 32 and fits ws[8] / s_x[256].
inline int q4_qsa_idx_threads(int idim) {
    const int clamped = std::clamp(idim, 1, kQ4QsaIdxMaxDim);
    return ((clamped + 31) / 32) * 32;
}

// MTP raw-key ring holds at least idx_block + BMAX rows so speculative draft steps never overwrite committed keys in
// the current incomplete block before rollback.
inline int q4_mtp_idx_raw_ring_cap(int idx_block, int bmax) { return std::max(idx_block + bmax, kQ4MtpIdxRingMin); }

inline size_t q4_mtp_idx_raw_bytes(int idx_block, int bmax, uint32_t idx_dim) {
    return static_cast<size_t>(q4_mtp_idx_raw_ring_cap(idx_block, bmax)) * idx_dim * sizeof(float);
}

TONA_Q4_RING_HD inline int q4_idx_effective_cap(int blk, int ring_cap) { return (ring_cap > 0) ? ring_cap : blk; }

TONA_Q4_RING_HD inline int q4_idx_ring_slot(int pos, int blk, int ring_cap) {
    return pos % q4_idx_effective_cap(blk, ring_cap);
}

#undef TONA_Q4_RING_HD

}  // namespace tona::cuda::kern
