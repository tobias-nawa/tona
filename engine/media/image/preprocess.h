// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Image -> input of the tower: size plan (per-projector resize/padding rules within a token budget), Pillow-compatible
// bicubic resize and normalization to planar float. Ported from llama.cpp tools/mtmd (MIT, see
// engine/third_party/README.md), which is the yardstick for the tower's input.
#pragma once

#include <vector>

#include "media/image/image_decode.h"
#include "media/image/mmproj.h"

namespace tona::vision {

struct Budget {
    int max_tokens = 1280;  // default of the server; a request lowers or raises it (detail)
    int min_tokens = 8;     // llama.cpp default for Qwen-VL; below it small images are enlarged
};

struct Plan {
    int px_w = 0, px_h = 0;          // aligned grid size, multiples of patch * merge
    int grid_w = 0, grid_h = 0;      // patches per row and column (px / patch)
    int resize_w = 0, resize_h = 0;  // target size for resize_bicubic (0 means use px_w, px_h)
    int extra_rows = 0;              // extra rows emitted beyond merged patches (Pixtral [IMG_BREAK])
    int eff_resize_w() const { return resize_w > 0 ? resize_w : px_w; }
    int eff_resize_h() const { return resize_h > 0 ? resize_h : px_h; }
    int tokens() const { return grid_w * grid_h / 4 + extra_rows; }
};

// Throws std::invalid_argument for an image without pixels or an impossible budget; tiny images are enlarged
Plan plan_image(int w, int h, const TowerDims& d, const Budget& b);

// Pillow-style resize (bicubic, antialiased, fixed-point), the reference processors' algorithm
Image resize_bicubic(const Image& src, int w, int h);

// Planar float [3][h][w]: (v / 255 - mean) / std
std::vector<float> normalize_planar(const Image& img, const TowerDims& d);
// Plan-aware normalization: pads Inkling2v bottom/right to (plan.px_w, plan.px_h) with (-1 - mean*255) / (std*255)
std::vector<float> normalize_planar(const Image& img, const TowerDims& d, const Plan& plan);

// Positions of the patches in merge order (the 2 x 2 blocks one after the other): y and x of patch i
struct PatchPos {
    int y, x;
};
std::vector<PatchPos> patch_positions(const Plan& p);

}  // namespace tona::vision
