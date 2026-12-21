// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// FP32 reference of the Qwen2-VL vision tower: patch embedding (two frames), 2D rotary attention over the whole image,
// quick_gelu MLP, and the patch merger down to the width of the language model.
#pragma once

#include <vector>

#include "models/mineru/hparams.h"
#include "models/mineru/image_prep.h"
#include "models/mineru/oracle_ops.h"

namespace tona::mineru::ref {

// Image features [grid_h * grid_w / merge^2, proj_dim]. `cancel` is polled between blocks; when it is set the result
// is empty.
std::vector<float> encode_image(const PreparedImage& img, const VisionHparams& hp, const VisionWeights& w, int threads,
                                const std::atomic<bool>* cancel = nullptr, const Kernels& kernels = {});

// Rotary angles of the patches in merge order: for patch p, entry [p * head_dim / 2 + i] is the angle of the pair
// (i, i + head_dim / 2): the first half of the pairs turns with the row, the second half with the column.
std::vector<float> vision_rope_angles(int grid_h, int grid_w, int merge, int head_dim, float base);

}  // namespace tona::mineru::ref
