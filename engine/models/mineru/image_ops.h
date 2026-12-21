// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Image steps of the page pipeline: bicubic resize with the PIL filter, crop, rotation and the size rules of
// mineru-vl-utils (OpenDataLab, Apache-2.0, mineru_client.py: resize_by_need, prepare_for_extract).
#pragma once

#include "models/mineru/page_types.h"

namespace tona::mineru {

// Resize with the bicubic filter of PIL (Image.Resampling.BICUBIC, support widened when shrinking, 8-bit passes).
Rgb resize_bicubic(const Rgb& in, int out_w, int out_h);

// PIL Image.crop: the box edges are rounded to the nearest integer (halves to even) and clipped to the image.
Rgb crop_box(const Rgb& in, double x0, double y0, double x1, double y1);

// PIL Image.rotate(angle, expand=True): counterclockwise by 90, 180 or 270 degrees; any other angle returns a copy.
Rgb rotate_ccw(const Rgb& in, int angle);

// Pads very elongated crops with white to at most `max_edge_ratio` and scales up crops shorter than `min_edge` pixels.
Rgb resize_by_need(const Rgb& in, int min_edge = 28, double max_edge_ratio = 50.0);

}  // namespace tona::mineru
