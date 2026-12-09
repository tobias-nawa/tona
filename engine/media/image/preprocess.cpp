// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/image/preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tona::vision {

namespace {

// llama.cpp calc_size_preserved_ratio with round_half_even: float arithmetic on purpose, the same rounding as the
// reference
int round_by(float x, int f) { return int(std::nearbyint(x / float(f))) * f; }
int ceil_by(float x, int f) { return int(std::ceil(x / float(f))) * f; }
int floor_by(float x, int f) { return int(std::floor(x / float(f))) * f; }

double bicubic(double x) {
    constexpr double a = -0.5;  // Pillow's value (ggml uses -0.75)
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

constexpr int kPrecision = 22;  // 32 bits - 8 (pixel) - 2 (headroom)

struct Taps {
    int ksize = 0;
    std::vector<int> bounds;       // per output: first input index, count
    std::vector<int32_t> weights;  // per output: ksize fixed-point weights
};

Taps make_taps(int in, int out) {
    Taps t;
    const double scale = double(in) / out, filterscale = std::max(scale, 1.0), support = 2.0 * filterscale;
    t.ksize = int(std::ceil(support)) * 2 + 1;
    t.bounds.resize(size_t(out) * 2);
    t.weights.assign(size_t(out) * t.ksize, 0);
    std::vector<double> w(size_t(t.ksize));
    for (int xx = 0; xx < out; xx++) {
        const double center = (xx + 0.5) * scale;
        const int xmin = std::max(0, int(std::lround(center - support)));
        const int cnt = std::min(int(std::lround(center + support)), in) - xmin;
        double sum = 0;
        for (int x = 0; x < cnt; x++) sum += (w[size_t(x)] = bicubic((x + xmin - center + 0.5) / filterscale));
        t.bounds[size_t(xx) * 2] = xmin, t.bounds[size_t(xx) * 2 + 1] = cnt;
        for (int x = 0; x < cnt; x++) {
            const double v = sum != 0.0 ? w[size_t(x)] / sum : w[size_t(x)];
            // Pillow adds +-0.5 and truncates toward zero
            t.weights[size_t(xx) * t.ksize + x] = int32_t(v * std::ldexp(1.0, kPrecision) + (v < 0 ? -0.5 : 0.5));
        }
    }
    return t;
}

uint8_t clip8(int v) { return uint8_t(std::clamp(v, 0, 255)); }

std::vector<uint8_t> pass_h(const std::vector<uint8_t>& src, int in_w, int h, int out_w, const Taps& t) {
    std::vector<uint8_t> out(size_t(out_w) * h * 3);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < out_w; x++) {
            const int xmin = t.bounds[size_t(x) * 2], cnt = t.bounds[size_t(x) * 2 + 1];
            const int32_t* k = &t.weights[size_t(x) * t.ksize];
            const uint8_t* p = &src[(size_t(y) * in_w + xmin) * 3];
            int32_t s[3] = {1 << (kPrecision - 1), 1 << (kPrecision - 1), 1 << (kPrecision - 1)};
            for (int i = 0; i < cnt; i++)
                for (int c = 0; c < 3; c++) s[c] += p[i * 3 + c] * k[i];
            for (int c = 0; c < 3; c++) out[(size_t(y) * out_w + x) * 3 + c] = clip8(s[c] >> kPrecision);
        }
    return out;
}

std::vector<uint8_t> pass_v(const std::vector<uint8_t>& src, int w, int out_h, const Taps& t) {
    const size_t row = size_t(w) * 3;
    std::vector<uint8_t> out(row * out_h);
    std::vector<int32_t> acc(row);
    for (int y = 0; y < out_h; y++) {
        const int ymin = t.bounds[size_t(y) * 2], cnt = t.bounds[size_t(y) * 2 + 1];
        std::fill(acc.begin(), acc.end(), 1 << (kPrecision - 1));
        for (int i = 0; i < cnt; i++) {
            const uint8_t* s = &src[size_t(ymin + i) * row];
            const int32_t k = t.weights[size_t(y) * t.ksize + i];
            for (size_t j = 0; j < row; j++) acc[j] += s[j] * k;
        }
        for (size_t j = 0; j < row; j++) out[size_t(y) * row + j] = clip8(acc[j] >> kPrecision);
    }
    return out;
}

}  // namespace

Plan plan_image(int w, int h, const TowerDims& d, const Budget& b) {
    if (w <= 0 || h <= 0) throw std::invalid_argument("image has no pixels");
    const int align = d.patch * d.merge, cell = align * align;
    const int64_t max_px = int64_t(b.max_tokens) * cell, min_px = int64_t(b.min_tokens) * cell;
    if (b.max_tokens < 1 || b.min_tokens < 1 || max_px < min_px) throw std::invalid_argument("bad image token budget");
    int wb = std::max(align, round_by(float(w), align)), hb = std::max(align, round_by(float(h), align));
    if (int64_t(hb) * wb > max_px) {
        const float beta = std::max(1.0f, std::sqrt(float(hb) * float(wb) / float(max_px)));
        hb = std::max(align, floor_by(float(h) / beta, align)), wb = std::max(align, floor_by(float(w) / beta, align));
    } else if (int64_t(hb) * wb < min_px) {
        const float beta = std::sqrt(float(min_px) / (float(h) * float(w)));
        hb = ceil_by(float(h) * beta, align), wb = ceil_by(float(w) * beta, align);
    }
    // Enforce hb * wb <= max_px even for extreme aspect ratios where one side clamped up to align.
    if (int64_t(hb) * wb > max_px) {
        if (wb >= hb) {
            wb = std::max(align, static_cast<int>((max_px / hb) / align) * align);
            if (int64_t(hb) * wb > max_px) hb = std::max(align, static_cast<int>((max_px / wb) / align) * align);
        } else {
            hb = std::max(align, static_cast<int>((max_px / wb) / align) * align);
            if (int64_t(hb) * wb > max_px) wb = std::max(align, static_cast<int>((max_px / hb) / align) * align);
        }
    }
    Plan p;
    p.px_w = wb, p.px_h = hb, p.grid_w = wb / d.patch, p.grid_h = hb / d.patch;
    return p;
}

Image resize_bicubic(const Image& src, int w, int h) {
    if (w <= 0 || h <= 0) throw std::invalid_argument("bad resize target");
    if (src.w == w && src.h == h) return src;
    // Pillow resamples horizontally first, then vertically; a pass that changes nothing is skipped as it does
    std::vector<uint8_t> cur = src.rgb;
    int cur_w = src.w;
    if (w != src.w) cur = pass_h(cur, src.w, src.h, w, make_taps(src.w, w)), cur_w = w;
    if (h != src.h) cur = pass_v(cur, cur_w, h, make_taps(src.h, h));
    Image out;
    out.w = w, out.h = h, out.rgb = std::move(cur), out.hash = src.hash;  // the hash stays that of the source pixels
    return out;
}

std::vector<float> normalize_planar(const Image& img, const TowerDims& d) {
    const size_t n = size_t(img.w) * img.h;
    std::vector<float> out(n * 3);
    for (size_t i = 0; i < n; i++)
        for (int c = 0; c < 3; c++)
            out[size_t(c) * n + i] = (float(img.rgb[i * 3 + c]) / 255.0f - d.mean[c]) / d.stdev[c];
    return out;
}

std::vector<PatchPos> patch_positions(const Plan& p) {
    std::vector<PatchPos> pos;
    pos.reserve(size_t(p.grid_w) * p.grid_h);
    for (int ty = 0; ty < p.grid_h / 2; ty++)
        for (int tx = 0; tx < p.grid_w / 2; tx++)
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++) pos.push_back({ty * 2 + dy, tx * 2 + dx});
    return pos;
}

}  // namespace tona::vision
