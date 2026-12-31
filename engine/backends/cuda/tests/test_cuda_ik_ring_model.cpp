// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The host-expert ring on the mini Inkling model in normal mode: experts forced to host memory, a profile whose order
// is not the index order, wide passes. The logits of every pass and of the decode steps after it must be bit-equal
// with the ring off and with the ring on, and the ring must actually run (its start line is in the log of the second
// run only). It protects against a ring that computes with the wrong experts: the first ring assumed that the experts
// in VRAM are the ids [0, n) and gave other logits as soon as a profile put other ids there; the random order of this
// test makes that visible, and it fails when the ring does not start at all. Each run is a process of its own, because
// the ring switch is read once per process: ctest sets TONA_IK_HOST_RING and checks the start line of the ring in the
// log. Usage: test_cuda_ik_ring_model run MINI.gguf OUT, then test_cuda_ik_ring_model compare OUT_OFF OUT_ON. Needs the
// GPU and the mini model (tools/make_mini_model.py).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/models/inkling2/ik_forward.h"
#include "core/experts/expert_profile.h"
#include "testing/test_support.h"

namespace {

using namespace tona;

constexpr int kPass = 1024;      // the widest pass the child runs; the ring starts at the width its timed rates give
constexpr int kDecodeSteps = 4;  // single-token steps after the wide passes, on the KV rows they wrote
constexpr uint32_t kSeed = 7;

// Counts per layer in a random order: the most picked experts are any ids, not the first ones
std::vector<uint32_t> shuffled_counts(uint32_t layers, uint32_t experts) {
    std::mt19937 rng(kSeed);
    std::vector<uint32_t> counts(static_cast<size_t>(layers) * experts);
    for (uint32_t l = 0; l < layers; ++l) {
        std::vector<uint32_t> rank(experts);
        std::iota(rank.begin(), rank.end(), 1u);
        std::shuffle(rank.begin(), rank.end(), rng);
        std::copy(rank.begin(), rank.end(), counts.begin() + static_cast<ptrdiff_t>(l) * experts);
    }
    return counts;
}

// One run: logits of two wide passes and the decode steps after them, as raw floats in `out`
int run(const std::string& model, const std::string& out) {
    const Inkling2LoopModel m(model);
    const std::string profile = "ring_model_profile.bin";
    if (!backend::write_expert_profile(profile.c_str(), backend::ExpertLayout::uniform(m.hp().n_layer, m.hp().n_expert),
                                       shuffled_counts(m.hp().n_layer, m.hp().n_expert)))
        throw std::runtime_error("cannot write the expert profile");
    test::set_env("TONA_EXPERT_PROFILE", profile.c_str());
    test::set_env("TONA_DETERMINISTIC", "0");
    const Inkling2Hparams& h = m.hp();
    // A third of the experts of each layer in VRAM: every layer has host experts, and the share follows the model
    const int vram_experts = static_cast<int>(h.n_expert) / 3;
    cuda::IkForward fw(m, 2 * kPass + 64, kPass, vram_experts, {}, cuda::IkForwardFlags{0, false, false, 1});
    fw.warm();
    std::mt19937 rng(kSeed);
    std::vector<int32_t> tok(2 * kPass);
    for (int32_t& t : tok) t = static_cast<int32_t>(rng() % h.vocab_real);
    std::vector<float> all;
    std::vector<float> logits(h.vocab);
    const int n_log = 1;
    for (int p = 0; p < 2; ++p) {
        fw.forward(tok.data() + p * kPass, kPass, n_log, logits.data());
        all.insert(all.end(), logits.begin(), logits.end());
    }
    for (int s = 0; s < kDecodeSteps; ++s) {
        const std::vector<float> l = fw.step(tok[static_cast<size_t>(s)]);
        all.insert(all.end(), l.begin(), l.end());
    }
    std::ofstream(out, std::ios::binary)
        .write(reinterpret_cast<const char*>(all.data()), static_cast<std::streamsize>(all.size() * sizeof(float)));
    return 0;
}

std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::string(argv[1]) == "run") return run(argv[2], argv[3]);
        if (argc == 4 && std::string(argv[1]) == "compare") {
            const std::string a = slurp(argv[2]), b = slurp(argv[3]);
            EXPECT(!a.empty());
            EXPECT(a == b);  // every logit bit-equal
            return tona::test::finish("test_cuda_ik_ring_model");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_cuda_ik_ring_model: %s\n", e.what());
        return 3;
    }
    std::fprintf(stderr, "usage: %s run MINI.gguf OUT | compare OUT_OFF OUT_ON\n", argv[0]);
    return 2;
}
