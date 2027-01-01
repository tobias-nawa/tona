// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Size plan, resize and normalization of images for all four vision tower families.
#include <cmath>

#include "media/image/preprocess.h"
#include "testing/test_support.h"

using namespace tona::vision;

namespace {

TowerDims qwen_dims() {
    TowerDims d;
    d.patch = 16, d.merge = 2;
    return d;
}

void test_plan() {
    const TowerDims d = qwen_dims();
    Budget big;
    big.max_tokens = 4096;
    Plan p = plan_image(1920, 1080, d, big);
    EXPECT(p.px_w == 1920 && p.px_h == 1088 && p.grid_w == 120 && p.grid_h == 68 && p.tokens() == 2040);
    p = plan_image(1920, 1080, d, {});
    EXPECT(p.px_w == 1504 && p.px_h == 832 && p.tokens() == 1222);
    EXPECT(plan_image(3840, 2160, d, {}).tokens() <= 1280);
    p = plan_image(1, 1, d, {});
    EXPECT(p.tokens() >= 8 && p.px_w % 32 == 0 && p.px_h % 32 == 0);
    EXPECT(plan_image(500, 400, d, {}).px_w % 32 == 0);
    EXPECT(tona::test::throws([&] { plan_image(0, 5, d, {}); }));
    Budget bad;
    bad.max_tokens = 4, bad.min_tokens = 8;
    EXPECT(tona::test::throws([&] { plan_image(10, 10, d, bad); }));
    for (int w = 1; w < 700; w += 37)
        for (int h = 1; h < 700; h += 41) {
            const Plan q = plan_image(w, h, d, {});
            EXPECT(q.px_w % 32 == 0 && q.px_h % 32 == 0 && q.tokens() >= 1 && q.tokens() <= 1280);
        }
}

void test_plan_extreme_aspect() {
    const TowerDims d = qwen_dims();
    const Plan wide = plan_image(16384, 1, d, Budget{.max_tokens = 256});
    EXPECT(wide.px_w % 32 == 0 && wide.px_h % 32 == 0 && wide.tokens() >= 1 && wide.tokens() <= 256);
    const Plan tall = plan_image(1, 16384, d, Budget{.max_tokens = 256});
    EXPECT(tall.px_w % 32 == 0 && tall.px_h % 32 == 0 && tall.tokens() >= 1 && tall.tokens() <= 256);
    const Plan tiny_cap = plan_image(16384, 1, d, Budget{.max_tokens = 1, .min_tokens = 1});
    EXPECT(tiny_cap.tokens() == 1);
}

void test_plan_inkling_pixtral() {
    TowerDims ik;
    ik.kind = ProjectorKind::Inkling2v, ik.patch = 20, ik.merge = 2;
    Plan p = plan_image(100, 60, ik, Budget{.max_tokens = 100, .min_tokens = 1});
    EXPECT(p.eff_resize_w() == 100);
    EXPECT(p.eff_resize_h() == 60);
    EXPECT(p.px_w == 120);
    EXPECT(p.px_h == 80);
    EXPECT(p.tokens() == 6);
    p = plan_image(4000, 3000, ik, Budget{.max_tokens = 100, .min_tokens = 1});
    EXPECT(p.px_w % 40 == 0);
    EXPECT(p.px_h % 40 == 0);
    EXPECT(p.eff_resize_w() <= p.px_w);
    EXPECT(p.eff_resize_h() <= p.px_h);
    EXPECT(p.tokens() >= 1);
    EXPECT(p.tokens() <= 100);
    p = plan_image(16384, 1, ik, Budget{.max_tokens = 64, .min_tokens = 1});
    EXPECT(p.tokens() >= 1);
    EXPECT(p.tokens() <= 64);
    EXPECT(p.px_w % 40 == 0);
    EXPECT(p.px_h % 40 == 0);

    TowerDims px;
    px.kind = ProjectorKind::Pixtral, px.patch = 14, px.merge = 2, px.preproc_image_size = 1540;
    p = plan_image(3080, 1540, px, Budget{.max_tokens = 4096, .min_tokens = 1});
    EXPECT(p.px_w == 1540);
    EXPECT(p.px_h == 784);
    EXPECT(p.extra_rows == (784 / 28) - 1);
    EXPECT(p.tokens() == (1540 / 28) * (784 / 28) + (784 / 28) - 1);
    p = plan_image(3080, 3080, px, Budget{.max_tokens = 25, .min_tokens = 1});
    EXPECT(p.px_w % 28 == 0);
    EXPECT(p.px_h % 28 == 0);
    EXPECT(p.tokens() <= 25);
    EXPECT(p.extra_rows == p.grid_h / 2 - 1);
}

void test_plan_nemotron() {
    TowerDims nm;
    nm.kind = ProjectorKind::NemotronOmni, nm.patch = 16, nm.merge = 2;
    nm.image_min_pixels = 32 * 32 * 4, nm.image_max_pixels = 32 * 32 * 16;
    Plan p = plan_image(16, 16, nm, Budget{.max_tokens = 100, .min_tokens = 1});
    EXPECT(p.tokens() >= 4);
    EXPECT(p.tokens() <= 16);
    EXPECT(p.px_w % 32 == 0);
    EXPECT(p.px_h % 32 == 0);
    p = plan_image(2000, 2000, nm, Budget{.max_tokens = 10, .min_tokens = 1});
    EXPECT(p.tokens() <= 10);
    EXPECT(p.px_w % 32 == 0);
    EXPECT(p.px_h % 32 == 0);
}

Image flat(int w, int h, uint8_t v) {
    Image im;
    im.w = w, im.h = h, im.rgb.assign(size_t(w) * h * 3, v);
    return im;
}

void test_resize() {
    const Image a = flat(64, 48, 117);
    EXPECT(resize_bicubic(a, 64, 48).rgb == a.rgb);
    const Image down = resize_bicubic(a, 32, 20), up = resize_bicubic(a, 100, 90);
    EXPECT(down.w == 32 && down.h == 20 && up.w == 100 && up.h == 90);
    for (const uint8_t v : down.rgb) EXPECT(v == 117);
    for (const uint8_t v : up.rgb) EXPECT(v == 117);
    Image ramp;
    ramp.w = 4, ramp.h = 1;
    for (int x = 0; x < 4; x++)
        for (int c = 0; c < 3; c++) ramp.rgb.push_back(uint8_t(x * 80));
    const Image two = resize_bicubic(ramp, 2, 1);
    EXPECT(two.rgb.size() == 6 && two.rgb[0] >= 20 && two.rgb[0] <= 60 && two.rgb[3] >= 180 && two.rgb[3] <= 225);
    EXPECT(tona::test::throws([&] { resize_bicubic(a, 0, 4); }));
}

void test_normalize_and_positions() {
    TowerDims d = qwen_dims();
    Image im;
    im.w = 2, im.h = 1;
    im.rgb = {0, 255, 51, 255, 0, 51};
    const auto f = normalize_planar(im, d);
    EXPECT(f.size() == 6);
    EXPECT(f[0] == -1.0f);
    EXPECT(f[1] == 1.0f);
    EXPECT(f[2] == 1.0f);
    EXPECT(f[3] == -1.0f);
    EXPECT(std::abs(f[4] - (51.0f / 255.0f - 0.5f) / 0.5f) < 1e-7f);

    TowerDims ik;
    ik.kind = ProjectorKind::Inkling2v, ik.patch = 2, ik.merge = 2;
    Plan pad_plan;
    pad_plan.px_w = 4, pad_plan.px_h = 4, pad_plan.grid_w = 2, pad_plan.grid_h = 2;
    pad_plan.resize_w = 2, pad_plan.resize_h = 1;
    const auto fp = normalize_planar(im, ik, pad_plan);
    EXPECT(fp.size() == size_t{3} * 16);
    const float expected_pad = (-1.0f - 0.5f * 255.0f) / (0.5f * 255.0f);
    EXPECT(std::abs(fp[0] - (-1.0f)) < 1e-6f);
    EXPECT(std::abs(fp[1] - 1.0f) < 1e-6f);
    EXPECT(std::abs(fp[2] - expected_pad) < 1e-6f);
    EXPECT(std::abs(fp[4] - expected_pad) < 1e-6f);

    Plan p;
    p.px_w = 64, p.px_h = 64, p.grid_w = 4, p.grid_h = 4;
    const auto pos = patch_positions(p);
    EXPECT(pos.size() == 16);
    EXPECT(pos[0].y == 0 && pos[0].x == 0);
    EXPECT(pos[1].y == 0 && pos[1].x == 1);
    EXPECT(pos[2].y == 1 && pos[2].x == 0);
    EXPECT(pos[3].y == 1 && pos[3].x == 1);
    EXPECT(pos[4].y == 0 && pos[4].x == 2);
    EXPECT(pos[8].y == 2 && pos[8].x == 0);
}

}  // namespace

int main() {
    return tona::test::run("vision_preprocess", [] {
        test_plan();
        test_plan_extreme_aspect();
        test_plan_inkling_pixtral();
        test_plan_nemotron();
        test_resize();
        test_normalize_and_positions();
    });
}
