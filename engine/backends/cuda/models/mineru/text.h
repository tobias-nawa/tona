// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA text model of the MinerU reader (Qwen2 with M-RoPE, grouped-query attention, SwiGLU): Q8_0 weights as stored,
// F16 activations on the matrix units, F32 residual stream, a paged F16 cache shared by up to 16 sequences. The passes
// between the products are models/mineru/gpu/reader_kernels.h; the products are text_kernels.h.
#pragma once

#include <memory>

#include "models/mineru/gpu_reader.h"

namespace tona::cuda::reader {

// The text model of `build`; arena.base null: it allocates for itself. Throws mineru::GpuFailed when a weight is not
// Q8_0 (F32 for the norms and biases) or the memory does not suffice.
std::unique_ptr<tona::mineru::GpuText> make_text(const tona::mineru::ReaderBuild& build,
                                                 const tona::mineru::GpuArena& arena);

// Bytes of device memory the text model allocates; never more than ReaderBytes counts for it.
int64_t text_bytes(const tona::mineru::ReaderBuild& build);

}  // namespace tona::cuda::reader
