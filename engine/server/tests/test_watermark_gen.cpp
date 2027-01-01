// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The text mark inside the generator (server/verify.cpp, draft.cpp): greedy output does not change, sampled output
// carries the mark, the exemptions hold, and speculation does not break it. Mock backend with flat logits.
#include <memory>
#include <string>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/generator.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"
#include "watermark/detect.h"

using tona::server::Generator;
using tona::server::Sampling;
using tona::test::TempDir;
using tona::test::lc::VOCAB;
using tona::test::lc::write_tiny_bolt;
using tona::test::preempt::PreemptBackend;
namespace wm = tona::watermark;

namespace {

struct Harness {
    TempDir dir;
    std::unique_ptr<tona::ModelBase> model;
    std::unique_ptr<tona::Tokenizer> tok;
    const tona::server::ChatFormat* chat = nullptr;

    Harness() : dir("watermark") {
        model = tona::load_model(write_tiny_bolt(dir, "tiny.gguf"));
        tok = std::make_unique<tona::Tokenizer>(model->gguf());
        chat = &tona::server::chat_format(model->chat_family());
    }
};

// Flat logits over the tokens 0..9 (the mock never produces them as EOS), the rest far below the sampler's window
std::vector<float> flat_row() {
    std::vector<float> r(VOCAB, -60.0f);
    for (int i = 0; i < 10; i++) r[(size_t)i] = 0.0f;
    return r;
}

std::vector<int32_t> run(Harness& h, bool flat, bool mtp, int n, const Sampling& smp) {
    PreemptBackend be(1, VOCAB, 4096, mtp);
    if (flat) be.flat_row = flat_row();
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.prefill({1, 2, 3, 4});
    std::vector<int32_t> out;
    gen.generate(n, [&](int32_t t) { return out.push_back(t), true; }, smp);
    return out;
}

Sampling sampled(bool mark, uint64_t seed) {
    Sampling s;
    s.temperature = 1.0f, s.seed = seed, s.mark = mark;
    return s;
}

// Greedy decoding has no draw to carry a mark: the request flag changes nothing
void test_greedy_is_unchanged(Harness& h) {
    for (const bool mtp : {false, true}) {
        Sampling a, b;
        b.mark = true;
        const auto x = run(h, false, mtp, 64, a), y = run(h, false, mtp, 64, b);
        EXPECT(x.size() == 64 && x == y);
    }
}

// Without the flag the sampler is what it was: the same seed gives the same tokens as before the mark existed
// (the stream of random numbers is untouched), and the mark changes the tokens
void test_flag_off_is_unchanged(Harness& h) {
    const auto a = run(h, true, false, 200, sampled(false, 5)), b = run(h, true, false, 200, sampled(false, 5));
    const auto c = run(h, true, false, 200, sampled(true, 5));
    EXPECT(a == b && a.size() == 200 && a != c);
}

void test_sampled_text_is_marked(Harness& h) {
    const wm::GateTables gates = wm::gate_tables(*h.tok);
    for (const bool mtp : {false, true}) {
        int found = 0, plain_flagged = 0;
        const int trials = 10;
        for (int i = 0; i < trials; i++) {
            const wm::Result on = wm::detect(run(h, true, mtp, 300, sampled(true, 100 + (uint64_t)i)), gates);
            const wm::Result off = wm::detect(run(h, true, mtp, 300, sampled(false, 200 + (uint64_t)i)), gates);
            found += wm::verdict(on) == wm::Verdict::marked, plain_flagged += wm::verdict(off) == wm::Verdict::marked;
        }
        std::printf("generator, mtp %d: marked %d of %d found, unmarked %d flagged\n", mtp, found, trials,
                    plain_flagged);
        EXPECT(found >= 9 && plain_flagged == 0);
    }
}

// The answer starts inside <think>: nothing is marked until the block closes (here it never does)
void test_reasoning_is_not_marked(Harness& h) {
    const wm::GateTables gates = wm::gate_tables(*h.tok);
    Sampling s = sampled(true, 9);
    s.start_in_think = true;
    const wm::Result r = wm::detect(run(h, true, false, 300, s), gates);
    EXPECT(wm::verdict(r) != wm::Verdict::marked && r.p_value > 1e-6);
}

}  // namespace

int main() {
    return tona::test::run("test_watermark_gen", [] {
        Harness h;
        test_greedy_is_unchanged(h);
        test_flag_off_is_unchanged(h);
        test_sampled_text_is_marked(h);
        test_reasoning_is_not_marked(h);
    });
}
