// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU reference encoder on one image: tona-vision-ref MMPROJ IMAGE OUT.f32 [MAX_TOKENS]
// Writes the rows for the language model (tokens x proj_dim floats), the decoded pixels as OUT.rgb (w, h as two int32,
// then RGB8) so another encoder gets exactly the same pixels, and prints the plan and the time.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

#include "media/image/encoder_ref.h"

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: tona-vision-ref MMPROJ IMAGE OUT.f32 [MAX_TOKENS]\n");
        return 2;
    }
    try {
        using namespace tona::vision;
        const Mmproj tower(argv[1]);
        std::ifstream f(argv[2], std::ios::binary);
        if (!f) throw std::runtime_error(std::string("cannot read ") + argv[2]);
        const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const Image img = decode_image(bytes.data(), bytes.size());
        Budget b;
        if (argc > 4) b.max_tokens = int(std::strtol(argv[4], nullptr, 10));
        const Plan plan = plan_image(img.w, img.h, tower.dims(), b);
        const Image tiny = resize_bicubic(img, plan.eff_resize_w(), plan.eff_resize_h());
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<float> rows = encode_ref(tower, tiny, plan);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::ofstream(argv[3], std::ios::binary)
            .write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size() * 4));
        std::ofstream rgb(std::string(argv[3]) + ".rgb", std::ios::binary);
        const int32_t dims[2] = {img.w, img.h};
        rgb.write(reinterpret_cast<const char*>(dims), sizeof dims);
        rgb.write(reinterpret_cast<const char*>(img.rgb.data()), std::streamsize(img.rgb.size()));
        printf("image %dx%d -> %dx%d, %d tokens x %d, encode %.2f s\n", img.w, img.h, plan.px_w, plan.px_h,
               plan.tokens(), tower.dims().proj_dim, s);
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    return 0;
}
