// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Development tool: one request through the model on a raw RGB file, to see the answer and the timings.
//   mineru_run <text.gguf> <mmproj.gguf> <in.rgb> <w> <h> <prompt> <max_tokens> <threads>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "models/mineru/mineru_model.h"

int main(int argc, char** argv) {
    if (argc != 9) {
        std::fprintf(stderr, "usage: mineru_run text.gguf mmproj.gguf in.rgb w h prompt max_tokens threads\n");
        return 2;
    }
    using namespace tona::mineru;
    std::ifstream is(argv[3], std::ios::binary);
    const std::vector<uint8_t> rgb{std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>()};
    LoadOptions lo;
    lo.n_threads = static_cast<int>(std::strtol(argv[8], nullptr, 10));
    const auto t0 = std::chrono::steady_clock::now();
    const auto model = Model::load(argv[1], argv[2], lo);
    GenerateRequest req;
    req.image = {rgb.data(), static_cast<int>(std::strtol(argv[4], nullptr, 10)),
                 static_cast<int>(std::strtol(argv[5], nullptr, 10))};
    req.prompt = argv[6];
    req.max_tokens = static_cast<int>(std::strtol(argv[7], nullptr, 10));
    req.sampling.no_repeat_ngram_size = 100;
    const auto t1 = std::chrono::steady_clock::now();
    const GenerateResult r = model->generate(req);
    const auto t2 = std::chrono::steady_clock::now();
    std::printf("%s\n", r.text.c_str());
    std::fprintf(stderr, "load %.2f s, request %.2f s, prompt %d tokens (image %d), %d new\n",
                 std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count(),
                 r.prompt_tokens, r.image_tokens, r.new_tokens);
    return 0;
}
