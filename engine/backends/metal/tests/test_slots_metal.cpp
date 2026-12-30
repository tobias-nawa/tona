// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A second conversation on Metal (backends/metal/slot_kv.h) on the mini Ornith and Bolt models: slot 1 holds nothing
// until its first use, its K and V grow in steps of 16 cells past three step boundaries with the same logits bit for
// bit as a cache made at the full context, and it gives its memory back when the server parks it.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "backends/metal/metal.h"
#include "models/nemotron_h/nemotron_h_moe.h"
#include "models/qwen35moe/qwen35moe.h"
#include "testing/test_support.h"

namespace {

constexpr int kPrompt = 40, kDecode = 30;  // 70 positions: steps 16, 32, 64 and 128

// The logits of a prompt and kDecode single-token passes on the current slot
std::vector<float> trace(tona::backend::Backend& be, uint32_t vocab) {
    std::vector<int32_t> tok(kPrompt + kDecode);
    for (size_t i = 0; i < tok.size(); i++) tok[i] = static_cast<int32_t>((i * 7 + 3) % vocab);
    be.reset();
    be.prefill(tok.data(), kPrompt, nullptr);
    std::vector<float> out;
    for (int t = kPrompt; t < kPrompt + kDecode; t++) {
        const float* lg = be.forward(&tok[t], 1);
        out.insert(out.end(), lg, lg + vocab);
        be.commit(1);
    }
    return out;
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

template <class Model>
void check(const char* name, const std::string& path) {
    const Model m(path);
    const uint32_t vocab = m.hp().vocab;
    tona::backend::CreateOptions opts{};
    opts.max_ctx = 256;
    tona::test::set_env("TONA_KV_STEP_INIT", "0");  // no steps: the planes hold the full context from the load
    const std::vector<float> full = trace(*tona::metal::create(m, opts), vocab);
    tona::test::set_env("TONA_KV_STEP_INIT", "16");
    auto be = tona::metal::create(m, opts);
    EXPECT(be->seqs() == 2 && be->slot_active(0) && !be->slot_active(1));
    EXPECT(be->kv_fits(1, kPrompt + kDecode) && !be->kv_fits(2, 1));  // a cold slot is checked with its storage
    const std::vector<float> s0 = trace(*be, vocab);
    be->use_slot(1);
    EXPECT(be->slot_active(1));
    const std::vector<float> s1 = trace(*be, vocab);
    EXPECT(same(s0, full) && same(s1, full));
    be->use_slot(0);
    EXPECT(be->deactivate_slot(1) && !be->slot_active(1) && !be->deactivate_slot(0));
    // Under tight GPU memory, admit_second_chat refuses cold slot 1 so the server takes turns on slot 0
    tona::test::set_env("TONA_TEST_METAL_WORKING_SET_MB", "1");
    EXPECT(!be->kv_fits(1, 1));
    bool refused = false;
    try {
        be->use_slot(1);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    EXPECT(refused && !be->slot_active(1) && be->slot() == 0);
    tona::test::set_env("TONA_TEST_METAL_WORKING_SET_MB", "");
    be->use_slot(1);
    EXPECT(be->slot_active(1) && be->deactivate_slot(1));
    std::printf("  %-6s slot 1 cold until used, %d positions in steps of 16: %s, parked: %s, tight-refused: yes\n",
                name, kPrompt + kDecode, same(s0, full) && same(s1, full) ? "same logits" : "DIFFERENT",
                be->slot_active(1) ? "STILL HELD" : "memory given back");
}

}  // namespace

static int run(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: test_slots_metal MINI_ORNITH.gguf MINI_BOLT.gguf\n");
        return 2;
    }
    tona::test::set_env("TONA_DETERMINISTIC", "1");
    tona::test::set_env("TONA_SEQS", "2");
    tona::metal::register_backend();
    const std::string ornith = argv[1], bolt = argv[2];
    return tona::test::run("slots_metal", [&] {
        check<tona::Qwen35MoeModel>("ornith", ornith);
        check<tona::NemotronHMoeModel>("bolt", bolt);
    });
}

int main(int argc, char** argv) {
    return tona::test::guard("slots_metal", [&] { return run(argc, argv); });
}
