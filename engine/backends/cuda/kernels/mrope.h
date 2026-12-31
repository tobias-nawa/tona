// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// M-RoPE axis choice shared by the CUDA attention kernels and their host test. Interleaved (IMRoPE) with the sections
// 11, 11, 10 of the 32 rotated pairs: pair i rotates by the time position for i % 3 == 0, the height for 1 and the
// width for 2, the choice of the HIP kernels (kernels/mega_dev.h rope_axis_pos) and of the reference they follow. Text
// carries one position on all three axes, which is the plain RoPE.
#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define TONA_MROPE_FN __host__ __device__ __forceinline__
#else
#define TONA_MROPE_FN inline
#endif

namespace tona::cuda::kern {

// axes: the (t, h, w) of the token, or nullptr for plain: the RoPE position of every pair
TONA_MROPE_FN int mrope_pair_pos(int pair, const int32_t* axes, int plain) { return axes ? axes[pair % 3] : plain; }

}  // namespace tona::cuda::kern
