// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU reference of the vision towers (qwen3vl_merger, inkling2v, pixtral, nemotron_omni): the ground truth the HIP and
// CUDA encoders are checked against, and the fallback where no GPU encoder exists. Plain F32 arithmetic, deterministic
// (every output element is computed by one thread in a fixed order).
#pragma once

#include <vector>

#include "media/image/mmproj.h"
#include "media/image/preprocess.h"

namespace tona::vision {

// Rows for the language model: plan.tokens() x dims.proj_dim floats
std::vector<float> encode_ref(const Mmproj& tower, const Image& resized, const Plan& plan);

// Pieces, exposed for the unit tests and for stage-by-stage comparison with the GPU encoder
std::vector<float> tensor_f32(const TensorInfo& t);  // F32, F16 or BF16 to float
// Patch embedding (+ bias / position / class tokens depending on projector kind): n_seq x n_embd
std::vector<float> embed_patches(const Mmproj& tower, const Image& resized, const Plan& plan);
// Learned position table resized to the grid (Qwen3VL: align_corners=true in merge order;
// Inkling2v / NemotronOmni: align_corners=false in raster order; empty when the tower has no position table)
std::vector<float> position_rows(const Mmproj& tower, const Plan& plan);

}  // namespace tona::vision
