// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/mineru/image_prep.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tona::mineru {

namespace {

constexpr int kPilPrecision = 22;       // PRECISION_BITS of Pillow's Resample.c
constexpr int kInt16Limit = 1 << 15;    // ATen keeps its uint8 weights in int16
constexpr int kMaxTorchPrecision = 22;  // ATen's upper bound for the precision search

double cubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

// The taps of every output index along one axis, as integers with `precision` fractional bits.
struct Axis {
    int precision = 0;
    std::vector<int> first;  // first input index per output index
    std::vector<int> count;  // number of taps per output index
    std::vector<int64_t> w;  // out_n * max_taps, row per output index
    int max_taps = 0;
};

Axis make_axis(int n_in, int n_out, bool torch_like) {
    const double scale = static_cast<double>(n_in) / n_out;
    const double filter_scale = std::max(scale, 1.0);
    const double support = 2.0 * filter_scale;
    Axis ax;
    ax.max_taps = static_cast<int>(std::ceil(support)) * 2 + 1;
    ax.first.resize(n_out);
    ax.count.resize(n_out);
    std::vector<double> wf(static_cast<size_t>(n_out) * ax.max_taps, 0.0);
    double max_abs = 0.0;
    for (int i = 0; i < n_out; ++i) {
        const double center = (i + 0.5) * scale;
        const int lo = std::max(static_cast<int>(std::trunc(center - support + 0.5)), 0);
        const int hi = std::min(static_cast<int>(std::trunc(center + support + 0.5)), n_in);
        double total = 0.0;
        for (int x = lo; x < hi; ++x) {
            const double v = cubic((x - center + 0.5) / filter_scale);
            wf[static_cast<size_t>(i) * ax.max_taps + (x - lo)] = v;
            total += v;
        }
        ax.first[i] = lo;
        ax.count[i] = hi - lo;
        for (int x = lo; x < hi; ++x) {
            double& v = wf[static_cast<size_t>(i) * ax.max_taps + (x - lo)];
            v /= total;
            max_abs = std::max(max_abs, std::fabs(v));
        }
    }
    int p = kPilPrecision;
    if (torch_like) {
        // ATen: the largest precision whose largest weight still fits int16 (checked against torchvision output).
        p = 0;
        while (p < kMaxTorchPrecision && static_cast<int64_t>(max_abs * static_cast<double>(1LL << p)) < kInt16Limit)
            ++p;
        --p;
    }
    ax.precision = p;
    ax.w.resize(wf.size());
    const double one = static_cast<double>(1LL << p);
    for (size_t i = 0; i < wf.size(); ++i) {
        const double v = wf[i];
        ax.w[i] = static_cast<int64_t>(v * one + (v < 0 ? -0.5 : 0.5));  // truncates toward zero, as C does in Pillow
    }
    return ax;
}

uint8_t clip8(int64_t acc, int precision) {
    const int64_t v = (acc + (1LL << (precision - 1))) >> precision;
    return static_cast<uint8_t>(std::clamp<int64_t>(v, 0, 255));
}

// Horizontal pass: [h, w_in, 3] -> [h, w_out, 3]
std::vector<uint8_t> pass_h(const uint8_t* in, int h, int w_in, const Axis& ax, int w_out) {
    std::vector<uint8_t> out(static_cast<size_t>(h) * w_out * 3);
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = in + static_cast<size_t>(y) * w_in * 3;
        uint8_t* dst = out.data() + static_cast<size_t>(y) * w_out * 3;
        for (int x = 0; x < w_out; ++x) {
            const int64_t* wt = ax.w.data() + static_cast<size_t>(x) * ax.max_taps;
            int64_t acc[3] = {0, 0, 0};
            for (int k = 0; k < ax.count[x]; ++k) {
                const uint8_t* px = row + static_cast<size_t>(ax.first[x] + k) * 3;
                for (int c = 0; c < 3; ++c) acc[c] += wt[k] * px[c];
            }
            for (int c = 0; c < 3; ++c) dst[x * 3 + c] = clip8(acc[c], ax.precision);
        }
    }
    return out;
}

// Vertical pass: [h_in, w, 3] -> [h_out, w, 3]
std::vector<uint8_t> pass_v(const uint8_t* in, int w, const Axis& ax, int h_out) {
    const size_t stride = static_cast<size_t>(w) * 3;
    std::vector<uint8_t> out(static_cast<size_t>(h_out) * stride);
    std::vector<int64_t> acc(stride);
    for (int y = 0; y < h_out; ++y) {
        std::fill(acc.begin(), acc.end(), 0);
        const int64_t* wt = ax.w.data() + static_cast<size_t>(y) * ax.max_taps;
        for (int k = 0; k < ax.count[y]; ++k) {
            const uint8_t* row = in + static_cast<size_t>(ax.first[y] + k) * stride;
            for (size_t i = 0; i < stride; ++i) acc[i] += wt[k] * row[i];
        }
        for (size_t i = 0; i < stride; ++i) out[static_cast<size_t>(y) * stride + i] = clip8(acc[i], ax.precision);
    }
    return out;
}

struct PatchSource {
    const uint8_t* px;
    int width;
    const float* mean255;
    const float* std255;
    int patch;
    int temporal;
};

// One patch row: channel, frame, y, x. The frames of the temporal pair are copies of the still image.
void fill_patch(const PatchSource& s, int y0, int x0, float* dst) {
    for (int c = 0; c < 3; ++c) {
        for (int ty = 0; ty < s.patch; ++ty) {
            for (int tx = 0; tx < s.patch; ++tx) {
                const uint8_t u = s.px[(static_cast<size_t>(y0 + ty) * s.width + x0 + tx) * 3 + c];
                const float v = (static_cast<float>(u) - s.mean255[c]) / s.std255[c];
                for (int ti = 0; ti < s.temporal; ++ti) {
                    dst[((static_cast<size_t>(c) * s.temporal + ti) * s.patch + ty) * s.patch + tx] = v;
                }
            }
        }
    }
}

}  // namespace

std::vector<uint8_t> resize_bicubic_u8(const ImageRgb& in, int out_w, int out_h, bool torch_like) {
    if (!in.data || in.width <= 0 || in.height <= 0 || out_w <= 0 || out_h <= 0) {
        throw std::runtime_error("resize: empty image or target size");
    }
    const Axis ax = make_axis(in.width, out_w, torch_like);
    const Axis ay = make_axis(in.height, out_h, torch_like);
    // ATen always runs the horizontal pass first. Pillow (Resample.c, ImagingResampleInner) runs the vertical pass
    // first when the height shrinks by more than twice the amount the width does.
    const int shrink_h = in.height - out_h, shrink_w = in.width - out_w;
    const bool vertical_first = !torch_like && shrink_h > 0 && shrink_h > shrink_w * 2;
    if (vertical_first) {
        const auto mid = pass_v(in.data, in.width, ay, out_h);
        return pass_h(mid.data(), out_h, in.width, ax, out_w);
    }
    const auto mid = pass_h(in.data, in.height, in.width, ax, out_w);
    return pass_v(mid.data(), out_w, ay, out_h);
}

std::vector<uint8_t> resize_rgb_bicubic(const ImageRgb& in, int out_w, int out_h) {
    return resize_bicubic_u8(in, out_w, out_h, false);
}

std::pair<int, int> smart_resize(int height, int width, int factor, int min_pixels, int max_pixels) {
    if (height <= 0 || width <= 0) throw std::runtime_error("image has no pixels");
    const double ratio = static_cast<double>(std::max(height, width)) / std::min(height, width);
    if (ratio > 200.0) throw std::runtime_error("image aspect ratio must be smaller than 200");
    int64_t h_bar = static_cast<int64_t>(std::nearbyint(static_cast<double>(height) / factor)) * factor;
    int64_t w_bar = static_cast<int64_t>(std::nearbyint(static_cast<double>(width) / factor)) * factor;
    if (h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(height) * width / max_pixels);
        h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(height / beta / factor)) * factor);
        w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(width / beta / factor)) * factor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
        h_bar = static_cast<int64_t>(std::ceil(height * beta / factor)) * factor;
        w_bar = static_cast<int64_t>(std::ceil(width * beta / factor)) * factor;
    }
    return {static_cast<int>(h_bar), static_cast<int>(w_bar)};
}

PreparedImage prepare_image(const ImageRgb& img, const VisionHparams& hp, int min_pixels, int max_pixels) {
    if (!img.data || img.width <= 0 || img.height <= 0) throw std::runtime_error("image has no pixels");
    const int factor = hp.patch * hp.merge;
    const auto [rh, rw] = smart_resize(img.height, img.width, factor, min_pixels, max_pixels);
    std::vector<uint8_t> resized;
    const uint8_t* px = img.data;
    if (rh != img.height || rw != img.width) {  // torchvision returns an image of the target size untouched
        resized = resize_bicubic_u8(img, rw, rh, true);
        px = resized.data();
    }
    // Fused rescale and normalize of the processor: (u8 - mean * 255) / (std * 255) in float32.
    float mean255[3], std255[3];
    for (int c = 0; c < 3; ++c) {
        mean255[c] = hp.mean[c] * 255.0f;
        std255[c] = hp.stddev[c] * 255.0f;
    }
    PreparedImage out;
    out.grid_h = rh / hp.patch;
    out.grid_w = rw / hp.patch;
    const int p = hp.patch, m = hp.merge;
    const size_t row_len = static_cast<size_t>(3) * hp.temporal * p * p;
    out.pixels.resize(static_cast<size_t>(out.grid_h) * out.grid_w * row_len);
    PatchSource src{px, rw, mean255, std255, p, hp.temporal};
    size_t patch_idx = 0;
    for (int by = 0; by < out.grid_h / m; ++by) {
        for (int bx = 0; bx < out.grid_w / m; ++bx) {
            for (int i = 0; i < m * m; ++i, ++patch_idx) {
                fill_patch(src, (by * m + i / m) * p, (bx * m + i % m) * p, out.pixels.data() + patch_idx * row_len);
            }
        }
    }
    return out;
}

}  // namespace tona::mineru
