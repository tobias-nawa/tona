// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA vision tower of the MinerU reader: the same passes as the HIP tower (models/mineru/gpu/reader_kernels.h), the
// matrix product on tensor cores. F16 weights and activations, F32 residual stream and accumulators. One call takes
// several images; the attention of an image never sees another.
#pragma once

#include <memory>

#include "models/mineru/gpu_reader.h"

namespace tona::cuda::reader {

// The tower of `build` (placement Resident or Streamed) in the memory of `arena`; arena.base null: it allocates for
// itself. Throws mineru::GpuFailed when a weight is not F16 or the memory does not suffice.
std::unique_ptr<tona::mineru::GpuTower> make_tower(const tona::mineru::ReaderBuild& build,
                                                   const tona::mineru::GpuArena& arena);

// Bytes of device memory the tower allocates for these shapes; never more than ReaderBytes counts for it.
int64_t tower_bytes(const tona::mineru::ReaderBuild& build);

}  // namespace tona::cuda::reader
