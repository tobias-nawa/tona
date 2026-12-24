// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Metal vision tower of the MinerU reader (Qwen2-VL ViT, F16 weights, 2x2 merger): F32 rows through the prefill GEMMs
// of gemm.metal, the full attention of each image on the 8x8 matrix units (kernels/mineru_tower.metal). Resident: every
// layer in its own pieces; streamed: two staging pieces, a layer copied from the file mapping before it runs.
// Objective-C++ only.
#pragma once

#include <memory>
#include <vector>

#include "backends/metal/device.h"
#include "models/mineru/gpu_pieces.h"
#include "models/mineru/gpu_reader.h"

namespace tona::metal::mineru {

// The pieces of the shared list the Metal tower takes: the F16 work pieces of the HIP and CUDA towers (normed rows,
// attention output, activation, patch input) give way to one F32 piece of n x E, as the F32 GEMMs read F32 rows (the
// patch input and the activation live in work.y); never more than the plan
std::vector<tona::mineru::ReaderPiece> metal_tower_pieces(const tona::mineru::ReaderBuild& build);

// The tower of `build` on `dev`. Throws mineru::GpuFailed for weights that are not F16, a head size without an
// attention kernel, or a buffer that cannot be made.
std::unique_ptr<tona::mineru::GpuTower> make_tower(const tona::mineru::ReaderBuild& build, std::shared_ptr<Device> dev);

}  // namespace tona::metal::mineru
