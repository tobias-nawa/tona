// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA encoder against the CPU reference on one image: tona-vision-cuda MMPROJ IMAGE [MAX_TOKENS] [--stream]
// Prints the plan, the time of the encoders, the row cosine (min, mean) and the relative error (mean, max) of the rows.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "backends/cuda/vision/encoder_cuda.h"

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void report(const std::vector<float>& a, const std::vector<float>& b, int width) {
    double cmin = 1, csum = 0, rsum = 0, rmax = 0, amax = 0;
    const size_t rows = a.size() / size_t(width);
    for (size_t r = 0; r < rows; r++) {
        double dot = 0, na = 0, nb = 0, diff = 0;
        for (int i = 0; i < width; i++) {
            const double x = a[r * width + i], y = b[r * width + i];
            dot += x * y, na += x * x, nb += y * y, diff += (x - y) * (x - y);
            amax = std::fmax(amax, std::fabs(x - y));
        }
        const double c = dot / std::sqrt(na * nb), rel = std::sqrt(diff / nb);
        cmin = std::fmin(cmin, c), csum += c, rsum += rel, rmax = std::fmax(rmax, rel);
    }
    printf("rows %zu, cosine min %.5f mean %.6f, relative error mean %.3f%% max %.2f%%, max abs %.4f\n", rows, cmin,
           csum / double(rows), 100 * rsum / double(rows), 100 * rmax, amax);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: tona-vision-cuda MMPROJ IMAGE [MAX_TOKENS] [--stream]\n");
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
        bool stream = false;
        for (int i = 3; i < argc; i++) {
            if (std::strcmp(argv[i], "--stream") == 0)
                stream = true;
            else
                b.max_tokens = int(std::strtol(argv[i], nullptr, 10));
        }
        const Plan plan = plan_image(img.w, img.h, tower.dims(), b);
        const Image tiny = resize_bicubic(img, plan.eff_resize_w(), plan.eff_resize_h());
        auto t0 = std::chrono::steady_clock::now();
        CudaEncoder enc(tower, stream ? TowerPlacement::Streamed : TowerPlacement::Resident);
        printf("load %.2f s, resident %.0f MB\n", seconds_since(t0), double(enc.resident_bytes()) / 1e6);
        enc.encode(tiny, plan);  // warm-up (kernels, allocator)
        std::vector<float> gpu;
        for (int run = 0; run < 3; run++) {
            t0 = std::chrono::steady_clock::now();
            gpu = enc.encode(tiny, plan);
            printf("image %dx%d -> %dx%d, %d tokens, gpu encode %.3f s\n", img.w, img.h, plan.px_w, plan.px_h,
                   plan.tokens(), seconds_since(t0));
        }
        t0 = std::chrono::steady_clock::now();
        const std::vector<float> ref = encode_ref(tower, tiny, plan);
        printf("cpu reference %.1f s\n", seconds_since(t0));
        report(gpu, ref, tower.dims().proj_dim);
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    return 0;
}
