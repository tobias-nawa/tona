// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Port of the image steps of mineru-vl-utils (OpenDataLab, Apache-2.0); the resize follows Pillow's Resample.c.
#include "models/mineru/image_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace tona::mineru {

namespace {

// Fixed-point precision of Pillow's resample coefficients (PRECISION_BITS = 32 - 8 - 2)
constexpr int kPrecisionBits = 22;

// Pillow's bicubic filter with a = -0.5
double bicubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

struct Taps {
    std::vector<int> first;  // first input index per output index
    std::vector<int> count;
    std::vector<int32_t> w;  // `stride` weights per output index
    int stride = 0;
};

Taps make_taps(int in_size, int out_size) {
    const double scale = static_cast<double>(in_size) / out_size;
    const double filterscale = std::max(scale, 1.0);
    const double support = 2.0 * filterscale;
    const double ss = 1.0 / filterscale;  // Pillow multiplies by the inverse
    Taps t;
    t.stride = static_cast<int>(std::ceil(support)) * 2 + 1;
    t.first.resize(out_size);
    t.count.resize(out_size);
    t.w.assign(static_cast<size_t>(out_size) * t.stride, 0);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        const int xmin = std::max(static_cast<int>(std::floor(center - support + 0.5)), 0);
        const int xmax = std::min(static_cast<int>(std::floor(center + support + 0.5)), in_size) - xmin;
        std::vector<double> k(xmax > 0 ? xmax : 0);
        double sum = 0.0;
        for (int x = 0; x < xmax; ++x) {
            k[x] = bicubic((x + xmin - center + 0.5) * ss);
            sum += k[x];
        }
        for (int x = 0; x < xmax; ++x) {
            const double n = sum != 0.0 ? k[x] / sum : k[x];
            const double scaled = n * (1 << kPrecisionBits);
            t.w[static_cast<size_t>(xx) * t.stride + x] =
                static_cast<int32_t>(scaled < 0 ? scaled - 0.5 : scaled + 0.5);
        }
        t.first[xx] = xmin;
        t.count[xx] = xmax;
    }
    return t;
}

uint8_t clip8(int64_t v) {
    const int64_t r = (v + (int64_t{1} << (kPrecisionBits - 1))) >> kPrecisionBits;
    return static_cast<uint8_t>(std::clamp<int64_t>(r, 0, 255));
}

Rgb resample_horizontal(const Rgb& in, int out_w) {
    const Taps t = make_taps(in.width, out_w);
    Rgb out{out_w, in.height, std::vector<uint8_t>(static_cast<size_t>(out_w) * in.height * 3)};
    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < out_w; ++x) {
            const int32_t* w = &t.w[static_cast<size_t>(x) * t.stride];
            for (int c = 0; c < 3; ++c) {
                int64_t acc = 0;
                for (int i = 0; i < t.count[x]; ++i) acc += static_cast<int64_t>(in.px(t.first[x] + i, y)[c]) * w[i];
                out.px(x, y)[c] = clip8(acc);
            }
        }
    }
    return out;
}

Rgb resample_vertical(const Rgb& in, int out_h) {
    const Taps t = make_taps(in.height, out_h);
    Rgb out{in.width, out_h, std::vector<uint8_t>(static_cast<size_t>(in.width) * out_h * 3)};
    for (int y = 0; y < out_h; ++y) {
        const int32_t* w = &t.w[static_cast<size_t>(y) * t.stride];
        for (int x = 0; x < in.width; ++x) {
            for (int c = 0; c < 3; ++c) {
                int64_t acc = 0;
                for (int i = 0; i < t.count[y]; ++i) acc += static_cast<int64_t>(in.px(x, t.first[y] + i)[c]) * w[i];
                out.px(x, y)[c] = clip8(acc);
            }
        }
    }
    return out;
}

}  // namespace

Rgb resize_bicubic(const Rgb& in, int out_w, int out_h) {
    if (in.width <= 0 || in.height <= 0 || out_w <= 0 || out_h <= 0) throw std::invalid_argument("empty image");
    // Pillow (Resample.c, horizontal_first) runs the vertical pass first when the height shrinks by more than twice
    // what the width shrinks, so that the horizontal pass has fewer rows. An axis whose size does not change is
    // skipped.
    const int dh = in.height - out_h, dw = in.width - out_w;
    const bool vertical_first = dh > 0 && dh > dw * 2;
    Rgb cur = in;
    if (vertical_first && cur.height != out_h) cur = resample_vertical(cur, out_h);
    if (cur.width != out_w) cur = resample_horizontal(cur, out_w);
    if (cur.height != out_h) cur = resample_vertical(cur, out_h);
    return cur;
}

Rgb crop_box(const Rgb& in, double x0, double y0, double x1, double y1) {
    const int ix0 = std::clamp(static_cast<int>(std::nearbyint(x0)), 0, in.width);
    const int iy0 = std::clamp(static_cast<int>(std::nearbyint(y0)), 0, in.height);
    const int ix1 = std::clamp(static_cast<int>(std::nearbyint(x1)), ix0, in.width);
    const int iy1 = std::clamp(static_cast<int>(std::nearbyint(y1)), iy0, in.height);
    Rgb out{ix1 - ix0, iy1 - iy0, {}};
    out.data.resize(static_cast<size_t>(out.width) * out.height * 3);
    for (int y = 0; y < out.height; ++y) {
        std::memcpy(out.px(0, y), in.px(ix0, iy0 + y), static_cast<size_t>(out.width) * 3);
    }
    return out;
}

Rgb rotate_ccw(const Rgb& in, int angle) {
    if (angle != 90 && angle != 180 && angle != 270) return in;
    const bool swap = angle != 180;
    Rgb out{swap ? in.height : in.width, swap ? in.width : in.height, {}};
    out.data.resize(in.data.size());
    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            int ox = 0, oy = 0;
            if (angle == 90) {
                ox = y;
                oy = in.width - 1 - x;
            } else if (angle == 180) {
                ox = in.width - 1 - x;
                oy = in.height - 1 - y;
            } else {
                ox = in.height - 1 - y;
                oy = x;
            }
            std::memcpy(out.px(ox, oy), in.px(x, y), 3);
        }
    }
    return out;
}

Rgb resize_by_need(const Rgb& in, int min_edge, double max_edge_ratio) {
    Rgb cur = in;
    const double ratio = static_cast<double>(std::max(cur.width, cur.height)) / std::min(cur.width, cur.height);
    if (ratio > max_edge_ratio) {
        int new_w = cur.width, new_h = cur.height;
        if (cur.width > cur.height) {
            new_h = static_cast<int>(std::ceil(cur.width / max_edge_ratio));
        } else {
            new_w = static_cast<int>(std::ceil(cur.height / max_edge_ratio));
        }
        Rgb padded{new_w, new_h, std::vector<uint8_t>(static_cast<size_t>(new_w) * new_h * 3, 255)};
        // Python: int((new - old) / 2), which truncates toward zero
        const int ox = static_cast<int>((new_w - cur.width) / 2.0);
        const int oy = static_cast<int>((new_h - cur.height) / 2.0);
        for (int y = 0; y < cur.height; ++y)
            std::memcpy(padded.px(ox, oy + y), cur.px(0, y), static_cast<size_t>(cur.width) * 3);
        cur = std::move(padded);
    }
    if (std::min(cur.width, cur.height) < min_edge) {
        const double scale = static_cast<double>(min_edge) / std::min(cur.width, cur.height);
        cur = resize_bicubic(cur, static_cast<int>(std::ceil(cur.width * scale)),
                             static_cast<int>(std::ceil(cur.height * scale)));
    }
    return cur;
}

}  // namespace tona::mineru
