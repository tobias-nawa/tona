// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Command line for compare_prep_pages.py: runs the engine's preprocessing on raw RGB files so that its output can be
// compared with transformers and PIL.
//   prep_dump prep <in.rgb> <w> <h> <out.f32>          pixel tensor of prepare_image, then "grid_h grid_w" on stdout
//   prep_dump pil  <in.rgb> <w> <h> <out_w> <out_h> <out.rgb>   resize_rgb_bicubic
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "models/mineru/image_prep.h"

namespace {

using namespace tona::mineru;

std::vector<uint8_t> read_file(const char* path) {
    std::ifstream is(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>()};
}

template <typename T>
void write_file(const char* path, const std::vector<T>& v) {
    std::ofstream os(path, std::ios::binary);
    os.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
}

}  // namespace

int num(const char* text) { return static_cast<int>(std::strtol(text, nullptr, 10)); }

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "prep" && argc == 6) {
        const auto rgb = read_file(argv[2]);
        VisionHparams hp;
        hp.patch = 14;
        hp.mean = {0.48145466f, 0.4578275f, 0.40821073f};
        hp.stddev = {0.26862954f, 0.26130258f, 0.27577711f};
        const PreparedImage out = prepare_image({rgb.data(), num(argv[3]), num(argv[4])}, hp);
        write_file(argv[5], out.pixels);
        std::printf("%d %d\n", out.grid_h, out.grid_w);
        return 0;
    }
    if (mode == "pil" && argc == 8) {
        const auto rgb = read_file(argv[2]);
        write_file(argv[7], resize_rgb_bicubic({rgb.data(), num(argv[3]), num(argv[4])}, num(argv[5]), num(argv[6])));
        return 0;
    }
    std::fprintf(stderr, "usage: prep_dump prep|pil ...\n");
    return 2;
}
