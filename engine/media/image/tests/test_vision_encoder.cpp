// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU reference encoder on the tiny hand-written tower: shapes, the parts that can be computed by hand, determinism.
#include <cmath>

#include "core/registry.h"
#include "gguf/gguf.h"
#include "media/image/encoder_ref.h"
#include "media/image/image_encoder.h"
#include "media/image/tests/vision_fixture.h"
#include "testing/test_support.h"

using namespace tona::vision;

namespace {

Image gradient(int w, int h) {
    Image im;
    im.w = w, im.h = h;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 3; c++) im.rgb.push_back(uint8_t((x * 17 + y * 29 + c * 61) % 256));
    return im;
}

Plan plan_8x8() {
    Plan p;
    p.px_w = 8, p.px_h = 8, p.grid_w = 4, p.grid_h = 4;
    return p;
}

void test_positions(const Mmproj& m) {
    const Plan p = plan_8x8();  // 3 x 3 table resized to 4 x 4, corners aligned
    const auto rows = position_rows(m, p);
    const auto table = tensor_f32(*m.pos);
    const int E = m.dims().n_embd;
    EXPECT(rows.size() == size_t(16 * E));
    const auto order = patch_positions(p);
    for (size_t i = 0; i < order.size(); i++) {
        const bool corner = (order[i].y == 0 || order[i].y == 3) && (order[i].x == 0 || order[i].x == 3);
        if (!corner) continue;
        const int sy = order[i].y == 3 ? 2 : 0, sx = order[i].x == 3 ? 2 : 0;
        for (int e = 0; e < E; e++) EXPECT(rows[i * E + e] == table[size_t(sy * 3 + sx) * E + e]);
    }
}

void test_embed(const Mmproj& m) {
    const Plan p = plan_8x8();
    Image flat;
    flat.w = 8, flat.h = 8, flat.rgb.assign(size_t{8} * 8 * 3, 255);  // every normalised value is 1.0
    const auto x = embed_patches(m, flat, p);
    const auto w0 = tensor_f32(*m.patch0), w1 = tensor_f32(*m.patch1), b = tensor_f32(*m.patch_b);
    const auto pos = position_rows(m, p);
    const int E = m.dims().n_embd;
    for (int e = 0; e < E; e++) {
        double sum = b[size_t(e)] + pos[size_t(e)];  // patch 0 sits at (0, 0)
        for (int i = 0; i < 3 * 2 * 2; i++) sum += double(w0[size_t(e) * 12 + i]) + double(w1[size_t(e) * 12 + i]);
        EXPECT(std::abs(x[size_t(e)] - sum) < 1e-5);
    }
}

void test_encode(const Mmproj& m) {
    const Plan p = plan_8x8();
    const Image a = gradient(8, 8);
    const auto r1 = encode_ref(m, a, p), r2 = encode_ref(m, a, p);
    EXPECT(r1.size() == size_t(p.tokens()) * m.dims().proj_dim && p.tokens() == 4);
    EXPECT(r1 == r2);  // bit-identical, also with several worker threads
    for (const float v : r1) EXPECT(std::isfinite(v));
    Image b = a;
    b.rgb[0] ^= 0x40;
    EXPECT(encode_ref(m, b, p) != r1);
    bool varied = false;
    for (size_t i = 1; i < r1.size(); i++) varied |= r1[i] != r1[0];
    EXPECT(varied);
    EXPECT(tona::test::throws([&] { encode_ref(m, gradient(12, 8), p); }));
}

// F16 and BF16 weights: normal, zero, subnormal, infinity and NaN; other types are refused
void test_tensor_types() {
    auto convert = [](uint32_t type, const std::vector<uint16_t>& raw) {
        tona::TensorInfo t;
        t.name = "w", t.type = type, t.dims = {raw.size()};
        t.data = reinterpret_cast<const uint8_t*>(raw.data());
        return tensor_f32(t);
    };
    const auto h = convert(1, {0x3c00, 0xc000, 0x0000, 0x0001, 0x7c00, 0x7e00});
    EXPECT(h[0] == 1.0f && h[1] == -2.0f && h[2] == 0.0f);
    EXPECT(std::abs(h[3] - 5.9604645e-8f) < 1e-12f);  // smallest subnormal half
    EXPECT(std::isinf(h[4]) && std::isnan(h[5]));
    const auto b = convert(30, {0x3f80, 0xc000});
    EXPECT(b[0] == 1.0f && b[1] == -2.0f);
    EXPECT(tona::test::throws([&] { convert(2, {0, 0}); }));
}

void test_encoder_factory(const Mmproj& m) {
    namespace reg = tona::backend::registry;
    reg::remove_vision("test-vision");
    EXPECT(!reg::has_vision("test-vision"));
    EXPECT(reg::create_vision("auto", m, false) == nullptr);
    bool seen_resident = false;
    reg::add_vision({"test-vision",
                     {},
                     [&](const Mmproj&, bool resident) {
                         seen_resident = resident;
                         return std::shared_ptr<ImageEncoder>{};
                     },
                     /*auto_pick=*/true});
    EXPECT(reg::has_vision("test-vision") && reg::has_vision("auto"));
    EXPECT(reg::create_vision("auto", m, true) == nullptr && seen_resident);
    reg::remove_vision("test-vision");
    EXPECT(!reg::has_vision("test-vision"));
}

}  // namespace

int main() {
    return tona::test::run("vision_encoder", [] {
        tona::test::TempDir tmp("encoder");
        tona::test::write_tiny_mmproj(tmp.path() / "t.gguf");
        const Mmproj m((tmp.path() / "t.gguf").string());
        test_positions(m);
        test_embed(m);
        test_encode(m);
        test_tensor_types();
        test_encoder_factory(m);
    });
}
