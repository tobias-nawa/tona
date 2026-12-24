// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP vision tower of the MinerU reader (Qwen2-VL tower: 32 blocks of full attention with 2D rotary, quick_gelu MLP,
// patch merger). F16 weights and activations on the matrix units, F32 residual stream and accumulators. One call takes
// several images; the attention of an image never sees another.
#pragma once

#include <memory>

#include "models/mineru/gpu_reader.h"

namespace tona::gpu::mineru {

// The tower of `build` (placement Resident or Streamed) in the memory of `arena` from `offset` on; arena.base null: the
// tower allocates for itself. Throws mineru::GpuFailed when a weight is not F16 or the memory does not suffice.
std::unique_ptr<tona::mineru::GpuTower> make_tower(const tona::mineru::ReaderBuild& build,
                                                   const tona::mineru::GpuArena& arena);

// Bytes of device memory the tower allocates for these shapes; never more than ReaderBytes counts for it.
int64_t tower_bytes(const tona::mineru::ReaderBuild& build);

}  // namespace tona::gpu::mineru
