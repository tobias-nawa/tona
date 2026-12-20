// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Qwen2-VL image preprocessing, identical to transformers' Qwen2VLImageProcessor (torchvision backend): smart resize
// to a multiple of 28, bicubic antialiased resize of 8-bit pixels as ATen does it, normalization, 14 x 14 patches in
// 2 x 2 merge order with the frame repeated for the temporal pair.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "models/mineru/hparams.h"
#include "models/mineru/mineru_model.h"

namespace tona::mineru {

// preprocessor_config.json of MinerU2.5-Pro-2605-1.2B (min_pixels, max_pixels); not stored in the GGUF pair.
inline constexpr int kMinPixels = 50176;
inline constexpr int kMaxPixels = 1605632;

struct PreparedImage {
    int grid_h = 0;  // in patches of 14 x 14
    int grid_w = 0;
    // [grid_h * grid_w, 3 * temporal * patch * patch]; patch rows in 2 x 2 merge order, each row c, t, y, x
    std::vector<float> pixels;
    int n_tokens(int merge) const { return grid_h * grid_w / (merge * merge); }
};

// Python's round() is half to even; std::nearbyint in the default rounding mode is the same.
std::pair<int, int> smart_resize(int height, int width, int factor, int min_pixels, int max_pixels);

// Throws std::runtime_error for an empty image or an aspect ratio above 200.
PreparedImage prepare_image(const ImageRgb& img, const VisionHparams& hp, int min_pixels = kMinPixels,
                            int max_pixels = kMaxPixels);

// The resize both public and internal paths share: separable bicubic (a = -0.5) with the support widened when
// shrinking, integer weights, 8-bit intermediate. `torch_like` follows ATen's uint8 kernel (horizontal pass first,
// weight precision chosen from the largest weight); otherwise PIL's 22-bit weights.
std::vector<uint8_t> resize_bicubic_u8(const ImageRgb& in, int out_w, int out_h, bool torch_like);

}  // namespace tona::mineru
