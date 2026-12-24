// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP language model of the MinerU reader (Qwen2 0.5B: 24 layers, grouped-query attention with M-RoPE, SwiGLU): Q8_0
// weights through the GGUF-format GEMM, F16 activations between the products, F32 residual stream. Up to
// max_seqs sequences share one paged attention cache; each pass runs rows of several sequences together.
#pragma once

#include <memory>

#include "models/mineru/gpu_reader.h"

namespace tona::gpu::mineru {

// The text model of `build` in the memory of `arena` (null base: allocated here). Throws mineru::GpuFailed when a
// weight type has no kernel or the memory does not suffice.
std::unique_ptr<tona::mineru::GpuText> make_text(const tona::mineru::ReaderBuild& build,
                                                 const tona::mineru::GpuArena& arena);

// Bytes of device memory the text model allocates; never more than ReaderBytes counts for it.
int64_t text_bytes(const tona::mineru::ReaderBuild& build);

}  // namespace tona::gpu::mineru
