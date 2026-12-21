// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Image steps of the page pipeline against the outputs of PIL (image_cases.json: bicubic resize, crop with rounded
// edges, rotation, the size rules of resize_by_need).
#include <cstdint>
#include <fstream>
#include <string>

#include "models/mineru/image_ops.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

using tona::mineru::Rgb;

namespace {

// The test image of the generator script: pixel values from a formula, no file
Rgb make_image(int w, int h) {
    Rgb im{w, h, std::vector<uint8_t>(static_cast<size_t>(w) * h * 3)};
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            im.px(x, y)[0] = static_cast<uint8_t>((x * 37 + y * 91) % 256);
            im.px(x, y)[1] = static_cast<uint8_t>((x * 11 + y * 53 + 7) % 256);
            im.px(x, y)[2] = static_cast<uint8_t>((x * 101 + y * 3 + 19) % 256);
        }
    }
    return im;
}

std::string fnv1a(const std::vector<uint8_t>& data) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const uint8_t v : data) h = (h ^ v) * 0x100000001b3ULL;
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

Rgb apply(const nlohmann::json& c) {
    const Rgb src = make_image(c["w"], c["h"]);
    const std::string op = c["op"];
    if (op == "resize") return tona::mineru::resize_bicubic(src, c["out_w"], c["out_h"]);
    if (op == "rotate") return tona::mineru::rotate_ccw(src, c["angle"]);
    if (op == "crop") {
        const auto& b = c["box"];
        return tona::mineru::crop_box(src, b[0], b[1], b[2], b[3]);
    }
    return tona::mineru::resize_by_need(src);
}

void test_cases_match_pil(const std::string& dir) {
    std::ifstream f(dir + "/image_cases.json");
    EXPECT(f.good());
    const auto cases = nlohmann::json::parse(f);
    EXPECT(cases.size() >= 20);
    for (const auto& c : cases) {
        const Rgb got = apply(c);
        const std::string label =
            std::string(c["op"]) + " " + std::to_string(int(c["w"])) + "x" + std::to_string(int(c["h"]));
        EXPECT(got.width == c["out_w"] && got.height == c["out_h"]);
        if (c.contains("hash")) {
            const std::string want_hash = c["hash"];
            if (fnv1a(got.data) != want_hash) std::fprintf(stderr, "hash differs: %s\n", label.c_str());
            EXPECT(fnv1a(got.data) == want_hash);
            continue;
        }
        const auto& want = c["out"];
        EXPECT(want.size() == got.data.size());
        size_t bad = 0;
        for (size_t i = 0; i < got.data.size() && i < want.size(); ++i) bad += got.data[i] != want[i].get<int>();
        if (bad) std::fprintf(stderr, "%s: %zu of %zu values differ\n", label.c_str(), bad, got.data.size());
        EXPECT(bad == 0);
    }
}

void test_errors() {
    bool threw = false;
    try {
        tona::mineru::resize_bicubic(Rgb{}, 4, 4);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    EXPECT(threw);
    // Rotation by another angle and a box outside the image
    const Rgb im = make_image(4, 3);
    EXPECT(tona::mineru::rotate_ccw(im, 45).data == im.data);
    const Rgb c = tona::mineru::crop_box(im, -5, -5, 100, 100);
    EXPECT(c.width == 4 && c.height == 3);
}

}  // namespace

int main(int argc, char** argv) {
    return tona::test::run("test_mineru_image_ops", [&] {
        const std::string dir = argc > 1 ? argv[1] : ".";
        test_cases_match_pil(dir);
        test_errors();
    });
}
