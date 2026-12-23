// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Every pass width 1 to 8 of the HIP backend of Ministral 3 gives the logits of the width-1 pass bit for bit
// (TONA_DETERMINISTIC=1, docs/backends/README.md#bit-identity), from position 0 through the first 96 positions, with
// partial commits. Positions below 64 and above are both covered: the attention split count once depended on the pass
// width below 64. Synthetic model (testing/mini_ministral3.h) with Q4_K and Q6_K weights, int8 and F16 KV cache. Needs
// the GPU.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <vector>

#include "backends/hip/models/ministral3/backend.h"
#include "models/ministral3/ministral3.h"
#include "testing/mini_ministral3.h"
#include "testing/test_support.h"

namespace {

int run(bool f16, const std::string& path) {
    if (f16)
        tona::test::set_env("TONA_MINISTRAL_KV", "f16");
    else
        tona::test::unset_env("TONA_MINISTRAL_KV");
    const tona::Mistral3Model m(path);
    const size_t V = m.hp().vocab;
    auto bk = tona::gpu::ministral3::create(m, 128);
    std::vector<int32_t> seq(96);
    for (size_t i = 0; i < seq.size(); i++) seq[i] = (int32_t)((i * 7 + 3) % V);
    std::vector<std::vector<float>> ref;
    for (size_t i = 0; i < seq.size(); i++) {
        const float* lg = bk->forward(&seq[i], 1);
        ref.emplace_back(lg, lg + V);
        bk->commit(1);
    }
    std::mt19937 rng(7);
    bk->reset();
    size_t pos = 0;
    int rows = 0, bad = 0;
    while (pos < seq.size()) {
        const int nb = (int)std::min<size_t>(1 + rng() % 8, seq.size() - pos);
        const float* lg = bk->forward(seq.data() + pos, nb);
        for (int t = 0; t < nb; t++, rows++)
            bad += std::memcmp(lg + (size_t)t * V, ref[pos + t].data(), V * sizeof(float)) != 0;
        const int keep = 1 + (int)(rng() % (uint32_t)nb);
        bk->commit(keep);
        pos += (size_t)keep;
    }
    std::printf("ministral3 hip widths (%s KV): %d rows, %d not bit-identical\n", f16 ? "F16" : "int8", rows, bad);
    return bad != 0;
}

}  // namespace

int main() {
    tona::test::set_env("TONA_DETERMINISTIC", "1");
    const std::string path = (std::filesystem::temp_directory_path() / "test_gpu_ministral3_widths.gguf").string();
    tona::testing::write_mini_ministral3(path, true);
    int fails = run(false, path);
    fails += run(true, path);
    std::filesystem::remove(path);
    return fails ? 1 : 0;
}
