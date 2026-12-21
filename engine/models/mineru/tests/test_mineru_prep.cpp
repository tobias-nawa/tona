// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Image preprocessing against transformers' Qwen2VLImageProcessor (sampled values of three synthetic images) and the
// resize helpers.
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

#include "models/mineru/image_prep.h"
#include "models/mineru/tests/prep_fixture.h"

namespace {

using namespace tona::mineru;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

// The pixels gen_prep_fixture.py defines by integer formulas.
std::vector<uint8_t> synthetic(int w, int h) {
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t* p = &px[(static_cast<size_t>(y) * w + x) * 3];
            p[0] = static_cast<uint8_t>((static_cast<int64_t>(x) * 7 + static_cast<int64_t>(y) * 3) % 256);
            p[1] = static_cast<uint8_t>((static_cast<int64_t>(x) * x + static_cast<int64_t>(y) * 5) % 256);
            p[2] = static_cast<uint8_t>(((x ^ y) * 5 + 17) % 256);
        }
    }
    return px;
}

VisionHparams clip_hparams() {
    VisionHparams hp;
    hp.patch = 14;
    hp.merge = 2;
    hp.temporal = 2;
    hp.mean = {0.48145466f, 0.4578275f, 0.40821073f};
    hp.stddev = {0.26862954f, 0.26130258f, 0.27577711f};
    return hp;
}

void test_smart_resize() {
    struct Row {
        int h, w;
        std::pair<int, int> want;
    };
    // Values from transformers' smart_resize(h, w, 28, 50176, 1605632)
    const Row rows[] = {
        {1036, 1036, {1036, 1036}}, {75, 100, {196, 280}},      {1685, 1191, {1484, 1064}}, {2339, 1654, {1484, 1064}},
        {56, 56, {224, 224}},       {4000, 3000, {1456, 1092}}, {28, 28, {224, 224}},       {5000, 30, {5012, 28}},
    };
    for (const Row& r : rows) {
        const auto got = smart_resize(r.h, r.w, 28, kMinPixels, kMaxPixels);
        check(got == r.want, "smart_resize matches transformers");
    }
    bool threw = false;
    try {
        (void)smart_resize(20, 5000, 28, kMinPixels, kMaxPixels);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "an aspect ratio above 200 is refused");
}

void test_fixture_cases() {
    const VisionHparams hp = clip_hparams();
    for (const test::PrepCase& c : test::kPrepCases) {
        const auto px = synthetic(c.width, c.height);
        const PreparedImage out = prepare_image({px.data(), c.width, c.height}, hp);
        check(out.grid_h == c.grid_h && out.grid_w == c.grid_w, "grid matches the processor");
        const size_t row = static_cast<size_t>(3) * 2 * 14 * 14;
        check(out.pixels.size() == static_cast<size_t>(c.grid_h) * c.grid_w * row, "pixel tensor size");
        double sum = 0.0;
        for (float v : out.pixels) sum += v;
        check(std::fabs(sum - c.sum) <= 1e-6 * std::fabs(c.sum) + 1e-3, "sum of the pixel tensor");
        int bad = 0;
        for (const test::PrepSample& s : c.samples) {
            if (s.index >= out.pixels.size() || std::fabs(out.pixels[s.index] - s.value) > 1e-6f) ++bad;
        }
        check(bad == 0, "sampled values equal the processor output");
    }
}

// Pillow runs the vertical pass first when the height shrinks by more than twice the width's shrink; the cases
// include both orders, and the other order gives another sum for each of them.
void test_pil_order() {
    for (const test::PilCase& c : test::kPilCases) {
        const auto px = synthetic(c.width, c.height);
        const auto out = resize_rgb_bicubic({px.data(), c.width, c.height}, c.out_w, c.out_h);
        check(out.size() == static_cast<size_t>(c.out_w) * c.out_h * 3, "resized size");
        int64_t sum = 0;
        for (uint8_t v : out) sum += v;
        check(sum == c.sum, "sum of the resized pixels equals PIL");
        int bad = 0;
        for (const test::PrepSample& s : c.samples) bad += out[s.index] != static_cast<uint8_t>(s.value);
        check(bad == 0, "sampled pixels equal PIL");
    }
}

void test_resize() {
    // A flat image stays flat under both weight rules, and an identity size returns the input.
    std::vector<uint8_t> flat(static_cast<size_t>(40) * 30 * 3, 77);
    const ImageRgb img{flat.data(), 40, 30};
    for (bool torch_like : {true, false}) {
        const auto up = resize_bicubic_u8(img, 100, 90, torch_like);
        const auto down = resize_bicubic_u8(img, 13, 7, torch_like);
        bool same = true;
        for (uint8_t v : up) same = same && v == 77;
        for (uint8_t v : down) same = same && v == 77;
        check(same, "flat image stays flat");
    }
    const auto px = synthetic(50, 40);
    const auto same = resize_rgb_bicubic({px.data(), 50, 40}, 50, 40);
    check(same == px, "resize to the same size is the identity");
    bool threw = false;
    try {
        (void)resize_rgb_bicubic({nullptr, 10, 10}, 5, 5);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "an empty image is refused");
    threw = false;
    try {
        (void)prepare_image({nullptr, 0, 0}, clip_hparams());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "prepare_image refuses an empty image");
}

}  // namespace

int main() {
    test_smart_resize();
    test_fixture_cases();
    test_pil_order();
    test_resize();
    if (g_failures == 0) std::printf("mineru_prep: ok\n");
    return g_failures == 0 ? 0 : 1;
}
