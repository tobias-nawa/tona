// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU reference of the Qwen3-VL tower (qwen3vl_merger): the ground truth the HIP and CUDA encoders are checked against,
// and the fallback where no GPU encoder exists. Plain F32 arithmetic, deterministic (every output element is computed
// by one thread in a fixed order). The structure follows llama.cpp tools/mtmd/models/qwen3vl.cpp, the yardstick.
#pragma once

#include <vector>

#include "media/image/mmproj.h"
#include "media/image/preprocess.h"

namespace tona::vision {

// Rows for the language model: plan.tokens() x dims.proj_dim floats, in the order of the 2 x 2 merge blocks
std::vector<float> encode_ref(const Mmproj& tower, const Image& resized, const Plan& plan);

// Pieces, exposed for the unit tests and for stage-by-stage comparison with the GPU encoder
std::vector<float> tensor_f32(const TensorInfo& t);  // F32, F16 or BF16 to float
// Patch embedding + bias + position embedding, in merge order: n_patches x n_embd
std::vector<float> embed_patches(const Mmproj& tower, const Image& resized, const Plan& plan);
// Learned position table resized (bilinear, corners aligned) to the grid and rearranged in merge order
std::vector<float> position_rows(const Mmproj& tower, const Plan& plan);

}  // namespace tona::vision
