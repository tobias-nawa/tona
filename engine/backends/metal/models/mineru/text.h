// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Metal language model of the MinerU page reader (Qwen2 0.5B: grouped-query attention with M-RoPE, SwiGLU): Q8_0
// weights through the prefill GEMMs of gemm.metal, F32 rows between the products, F16 cache. Up to max_seqs sequences
// share one paged cache; a pass runs rows of several sequences together. Objective-C++ only.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "backends/metal/device.h"
#include "models/mineru/gpu_pieces.h"
#include "models/mineru/gpu_reader.h"

namespace tona::metal::mineru {

// The pieces of the shared list (models/mineru/gpu_pieces.h) the Metal text model takes: all but the F16 copies of the
// rows, which the F32 GEMMs do not read (the rows they would hold live in the F32 pieces). Never more than the plan.
std::vector<tona::mineru::ReaderPiece> metal_text_pieces(const tona::mineru::ReaderBuild& build);

// The text model of `build` in memory of its own on `dev` (Metal allocates beside the chat model: the memory is shared
// with the CPU, nothing is lent). Throws mineru::GpuFailed when a weight type has no kernel or a buffer cannot be made.
std::unique_ptr<tona::mineru::GpuText> make_text(const tona::mineru::ReaderBuild& build, std::shared_ptr<Device> dev);

}  // namespace tona::metal::mineru
