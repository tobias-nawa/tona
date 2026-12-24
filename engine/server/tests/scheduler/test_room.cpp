// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Two conversations in the rows of one KV buffer (core/memory/kv_regions.h) under the engine: when one needs rows the
// other holds, the one with the lower priority waits or is parked, and no conversation loses a token or reads rows of
// the other.
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "core/memory/kv_regions.h"
#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/http_util.h"
#include "server/tests/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

namespace {

using tona::server::Engine;
using tona::server::Generator;
using tona::server::Job;
using tona::test::lc::VOCAB;
using tona::test::preempt::PreemptBackend;

// The mock of a backend with two conversations in one buffer of `rows` rows, handed out by KvRegions as the real
// backends do; a pass that would cross the end of its region throws, like the bound check of the HIP backend
class RegionBackend : public PreemptBackend {
public:
    explicit RegionBackend(int64_t rows) : PreemptBackend(2, VOCAB, rows, false), regions_(rows) {}

    bool kv_reserve(int64_t positions) override {
        const int s = slot();
        if (!regions_.find(s) && !regions_.place(s)) return block(s);
        for (;;) {
            const tona::backend::KvGrow g = regions_.grow(s, positions);
            if (g.kind == tona::backend::KvGrow::Ok) return true;
            if (g.kind == tona::backend::KvGrow::Evict) return blocker_ = g.victim, false;
            if (g.kind == tona::backend::KvGrow::Full) return false;
        }
    }
    int kv_blocker() const override { return blocker_; }
    bool slot_active(int s) const override { return PreemptBackend::slot_active(s) && (s == 0 || regions_.find(s)); }

    bool deactivate_slot(int s) override {
        const bool ok = PreemptBackend::deactivate_slot(s);
        if (ok) regions_.release(s);
        return ok;
    }
    void reset() override {
        regions_.release(slot());
        PreemptBackend::reset();
    }
    void commit(int m) override {
        PreemptBackend::commit(m);
        regions_.note_used(slot(), pos());
    }
    void prefill(const int32_t* tok, int n, std::vector<float>* nll) override {
        regions_.check_span(slot(), pos(), n);
        PreemptBackend::prefill(tok, n, nll);
        regions_.note_used(slot(), pos());
    }
    const float* forward(const int32_t* tok, int nb) override {
        regions_.check_span(slot(), pos(), nb);
        return PreemptBackend::forward(tok, nb);
    }

private:
    bool block(int s) {
        for (int o = 0; o < 2; o++)
            if (o != s && regions_.find(o)) blocker_ = o;
        return false;
    }
    tona::backend::KvRegions regions_;
    int blocker_ = -1;
};

struct Harness {
    tona::test::TempDir dir{"room"};
    std::unique_ptr<tona::ModelBase> model;
    std::unique_ptr<tona::Tokenizer> tok;
    const tona::server::ChatFormat* chat = nullptr;
    Harness() {
        model = tona::load_model(tona::test::lc::write_tiny_bolt(dir, "tiny.gguf"));
        tok = std::make_unique<tona::Tokenizer>(model->gguf());
        chat = &tona::server::chat_format(model->chat_family());
    }
};

std::shared_ptr<Job> make_job(std::vector<int32_t> prompt, int max_tok, const std::string& role) {
    auto j = std::make_shared<Job>();
    j->prompt = std::move(prompt);
    j->max_tokens = max_tok;
    j->smp.temperature = 0;
    j->role = role;
    return j;
}

std::string collect(Job& j) {
    std::string out;
    tona::server::drain(
        j, [&](const std::string& s) { return out += s, true; }, [] { return true; }, [] { return true; });
    return out;
}

std::string solo(Harness& h, const std::vector<int32_t>& prompt, int max_tok) {
    tona::test::set_env("TONA_AUTO_PREEMPT", "0");
    PreemptBackend be(1, VOCAB, 512, false);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto j = make_job(prompt, max_tok, "main");
    eng.submit(j);
    return collect(*j);
}

// Two conversations of 94 positions in a buffer of 128 rows: they do not fit side by side, so each one that grows into
// the rows of the other makes it wait or parks it, and every answer equals the answer it has alone
void test_two_long_conversations_share_a_small_buffer(Harness& h) {
    const std::vector<std::vector<int32_t>> prompts = {{1, 2, 3, 4}, {4, 1, 8, 2}};
    const std::string want0 = solo(h, prompts[0], 90), want1 = solo(h, prompts[1], 90);
    tona::test::set_env("TONA_AUTO_PREEMPT", "1");
    tona::test::set_env("TONA_PREEMPT_QUANTUM_MS", "0");
    tona::test::set_env("TONA_PARKED_PING_MS", "10");
    RegionBackend be(128);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto a = make_job(prompts[0], 90, "main"), b = make_job(prompts[1], 90, "main");
    eng.submit(a);
    eng.submit(b);
    std::string got[2];
    std::thread ta([&] { got[0] = collect(*a); }), tb([&] { got[1] = collect(*b); });
    ta.join(), tb.join();
    EXPECT(a->error.empty() && b->error.empty());
    EXPECT(got[0] == want0 && got[1] == want1);
    EXPECT(be.stash_calls.load() > 0 && be.unstash_calls.load() > 0);  // the rows were handed over by parking
}

// A role with a higher priority keeps its rows: the conversation of a sub-agent is the one that waits
void test_the_lower_priority_waits(Harness& h) {
    const std::vector<int32_t> pm = {2, 3, 4, 5}, ps = {7, 7, 1, 1};
    const std::string want_main = solo(h, pm, 90), want_sub = solo(h, ps, 90);
    tona::test::set_env("TONA_AUTO_PREEMPT", "1");
    tona::test::set_env("TONA_PREEMPT_QUANTUM_MS", "0");
    tona::test::set_env("TONA_PARKED_PING_MS", "10");
    RegionBackend be(128);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto m = make_job(pm, 90, "main"), s = make_job(ps, 90, "subagent");
    eng.submit(s);
    eng.submit(m);
    std::string got_m, got_s;
    std::thread tm([&] { got_m = collect(*m); }), ts([&] { got_s = collect(*s); });
    tm.join(), ts.join();
    EXPECT(m->error.empty() && s->error.empty());
    EXPECT(got_m == want_main && got_s == want_sub);
}

}  // namespace

int main() {
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "0");
    return tona::test::run("room", [] {
        Harness h;
        test_two_long_conversations_share_a_small_buffer(h);
        test_the_lower_priority_waits(h);
    });
}
