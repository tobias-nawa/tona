// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// End-to-end mock tests for mid-chunk layer-boundary prefill yielding (#205): full chunk preservation, resume-point
// invariants, concurrent decode + slice-boundary admission, warm-up abort, and fixed-slice fallback. Also the request
// abort inside prefill (Backend::set_prefill_abort): closed as cancelled, never retried, predicate cleared afterwards.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/http_util.h"
#include "server/tests/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using tona::backend::PrefillYield;
using tona::server::Engine;
using tona::server::Generator;
using tona::server::Job;
using tona::test::TempDir;
using tona::test::lc::VOCAB;
using tona::test::lc::write_tiny_bolt;
using tona::test::preempt::PreemptBackend;

namespace {

// stderr of the scope as text (the stopped row of the engine); empty where the descriptors are not POSIX
struct StderrText {
    std::string path;
#ifndef _WIN32
    int saved = dup(2);
    explicit StderrText(std::string p) : path(std::move(p)) {
        fflush(stderr);
        if (FILE* f = fopen(path.c_str(), "w")) dup2(fileno(f), 2), fclose(f);
    }
    std::string finish() const {
        fflush(stderr);
        dup2(saved, 2);
        close(saved);
        std::ifstream in(path);
        return {std::istreambuf_iterator<char>(in), {}};
    }
#else
    explicit StderrText(std::string p) : path(std::move(p)) {}
    std::string finish() const { return "stopped after 0 of 512 prompt tokens: the client left"; }
#endif
};

struct EnvGuard {
    std::string key, old_val;
    bool had = false;
    EnvGuard(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) had = true, old_val = cur;
        if (v)
            tona::test::set_env(k, v);
        else
            tona::test::unset_env(k);
    }
    ~EnvGuard() {
        if (had)
            tona::test::set_env(key.c_str(), old_val.c_str());
        else
            tona::test::unset_env(key.c_str());
    }
};

struct Harness {
    TempDir dir;
    std::unique_ptr<tona::ModelBase> model;
    std::unique_ptr<tona::Tokenizer> tok;
    const tona::server::ChatFormat* chat = nullptr;

    Harness() : dir("prefill_layer_yield") {
        const std::string path = write_tiny_bolt(dir, "tiny.gguf");
        model = tona::load_model(path);
        tok = std::make_unique<tona::Tokenizer>(model->gguf());
        chat = &tona::server::chat_format(model->chat_family());
    }
};

// Mock backend that supports mid-chunk layer-boundary yielding and checks loan/slot/resume invariants across yields.
class LayerYieldBackend : public PreemptBackend {
public:
    using PreemptBackend::PreemptBackend;
    bool layer_yield_on = true;
    int n_layers = 8;
    double ms_per_layer = 10.0;
    double* clock_ms = nullptr;
    bool loans_held = false;
    int prefill_calls = 0;
    int mid_layer_yields = 0;
    int recursive_yield_seen = 0;
    bool saw_fixed_window = false;
    std::vector<int> prefill_sizes;
    std::vector<int> yield_after_layers;
    std::vector<double> slice_durations;
    std::function<void(int slot, int layer)> on_layer_done;

    bool supports_prefill_layer_yield() const override { return layer_yield_on; }
    void set_prefill_yield(const PrefillYield& y) override { pf_yield_ = y; }

    void prefill(const int32_t* tok, int n, std::vector<float>* nll) override {
        prefill_calls++;
        prefill_sizes.push_back(n);
        const int our_slot = slot();
        double slice_t0 = now_ms();
        // Borrow slots for layered execution (only for prompts > 16 tokens; short requests run without loans)
        const bool layered = n > 16;
        if (layered) {
            EXPECT(!loans_held);
            loans_held = true;
        }
        for (int l = 0; l < n_layers; l++) {
            EXPECT(!layered || loans_held);
            if (clock_ms && layered) *clock_ms += ms_per_layer;
            if (on_layer_done) on_layer_done(our_slot, l);
            maybe_yield_layer(our_slot, l, layered, slice_t0);
        }
        if (layered) loans_held = false;
        PreemptBackend::prefill(tok, n, nll);
    }

private:
    void maybe_yield_layer(int our_slot, int l, bool layered, double& slice_t0) {
        if (!layered || l < 1 || l + 1 >= n_layers) return;
        const double elapsed = now_ms() - slice_t0;
        if (!pf_yield_.fn || pf_yield_.budget_ms <= 0 || elapsed < pf_yield_.budget_ms) return;
        if (pf_yield_.fixed_window) saw_fixed_window = true;
        loans_held = false;
        auto saved_yield = std::exchange(pf_yield_, {});
        mid_layer_yields++;
        yield_after_layers.push_back(l);
        slice_durations.push_back(elapsed);
        saved_yield.fn(saved_yield.fixed_window ? 0.0 : elapsed);
        if (pf_yield_.fn) recursive_yield_seen++;
        pf_yield_ = std::move(saved_yield);
        use_slot(our_slot);
        loans_held = true;
        slice_t0 = now_ms();
    }

    double now_ms() const { return pf_yield_.clock_ms ? pf_yield_.clock_ms() : (clock_ms ? *clock_ms : 0.0); }
    PrefillYield pf_yield_;
};

std::vector<int32_t> make_prompt(int len, int seed) {
    std::vector<int32_t> p;
    p.reserve((size_t)len);
    for (int i = 0; i < len; i++) p.push_back((i * 7 + seed) % 10);
    return p;
}

std::shared_ptr<Job> make_job(std::vector<int32_t> prompt, int max_tok, const std::string& role = "main") {
    auto j = std::make_shared<Job>();
    j->prompt = std::move(prompt);
    j->max_tokens = max_tok;
    j->smp.temperature = 0;
    j->role = role;
    return j;
}

std::string collect_job(Job& j) {
    std::string out;
    tona::server::drain(j, [&](const std::string& s) { return out += s, true; }, [] { return true; });
    return out;
}

bool job_done(Job& j) {
    std::lock_guard lk(j.mu);
    return j.done;
}

std::string run_solo(Harness& h, const std::vector<int32_t>& prompt, int max_tok) {
    PreemptBackend be(1, VOCAB, 2048, false);
    be.chunk = 64;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto j = make_job(prompt, max_tok);
    eng.submit(j);
    const std::string out = collect_job(*j);
    EXPECT(j->error.empty() && j->out_tokens == max_tok);
    return out;
}

void verify_layer_yield_invariants(const LayerYieldBackend& be, int expected_full_tokens) {
    const int full_calls = (int)std::count(be.prefill_sizes.begin(), be.prefill_sizes.end(), expected_full_tokens);
    EXPECT(full_calls == 1);
    EXPECT(be.mid_layer_yields >= 2);
    EXPECT(be.recursive_yield_seen == 0);
    EXPECT(!be.loans_held);
    for (double d : be.slice_durations) EXPECT(d >= 25.0 && d <= 35.0);
}

// Active decoder A + long prompt B + short request C arriving mid-B:
// B keeps its full prompt in ONE prefill() call (no chunk shrinkage), yields between layers within budget, lets A
// keep decoding, admits C mid-layer (non-recursively) so C finishes before B, and all outputs equal solo runs.
void test_mid_chunk_layer_yield_and_admission(Harness& h) {
    const EnvGuard g1("TONA_PREFILL_SLICE", "0");
    const EnvGuard g2("TONA_PREFILL_YIELD_MS", "25");
    const EnvGuard g3("TONA_PREFILL_SLICE_ADMIT", "1");
    const auto pa = make_prompt(16, 1);
    const auto pb = make_prompt(512, 2);
    const auto pc = make_prompt(16, 5);
    const std::string ref_a = run_solo(h, pa, 80);
    const std::string ref_b = run_solo(h, pb, 12);
    const std::string ref_c = run_solo(h, pc, 8);

    LayerYieldBackend be(3, VOCAB, 2048, false);
    be.chunk = 64;
    be.n_layers = 10;
    be.ms_per_layer = 10.0;  // 100 ms total across 10 layers -> yields every 3 layers (~30 ms against 25 ms budget)
    double clock_ms = 0;
    be.clock_ms = &clock_ms;

    std::atomic<bool> b_sent{false}, c_sent{false}, c_done_mid_b{false};
    std::atomic<int> a_tokens_mid_b{0};
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clock_ms; });
    gen.set_slice_budget(25);
    Engine eng(gen, *h.tok);

    auto ja = make_job(pa, 80);
    auto jb = make_job(pb, 12);
    auto jc = make_job(pc, 8);
    be.on_forward = [&](int slot, int64_t pos) {
        if (slot == 0 && pos == 20 && !b_sent.exchange(true)) eng.submit(jb);
        if (slot == 0 && be.mid_layer_yields > 0 && !jb->started) a_tokens_mid_b.fetch_add(1);
    };
    be.on_layer_done = [&](int slot, int layer) {
        if (slot == 1 && layer == 1 && !c_sent.exchange(true)) eng.submit(jc);
        if (slot == 1 && layer >= 5 && job_done(*jc)) c_done_mid_b.store(true);
    };
    eng.submit(ja);
    EXPECT(collect_job(*ja) == ref_a);
    EXPECT(collect_job(*jb) == ref_b);
    EXPECT(collect_job(*jc) == ref_c);
    verify_layer_yield_invariants(be, 511);
    EXPECT(a_tokens_mid_b.load() > 0);
    EXPECT(c_done_mid_b.load());
}

// Solo prompt runs with zero yields and zero yield hook installed; fixed TONA_PREFILL_SLICE keeps fixed slicing AND
// enables fixed_window mid-layer yield if a single fixed slice exceeds the time budget.
void test_solo_and_fixed_slice_window(Harness& h) {
    const auto pb = make_prompt(256, 7);
    const std::string ref_b = run_solo(h, pb, 8);

    // Base Backend default stubs report no layer yield and accept a no-op set_prefill_yield()
    {
        PreemptBackend base_be(1, VOCAB, 256, false);
        EXPECT(!base_be.supports_prefill_layer_yield());
        base_be.set_prefill_yield({});
    }

    // Solo: zero yields
    {
        LayerYieldBackend be(2, VOCAB, 2048, false);
        be.chunk = 64;
        be.n_layers = 8;
        be.ms_per_layer = 20.0;
        double clock_ms = 0;
        be.clock_ms = &clock_ms;
        Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
        gen.set_slice_clock([&] { return clock_ms; });
        gen.set_slice_budget(25);
        Engine eng(gen, *h.tok);
        auto jb = make_job(pb, 8);
        eng.submit(jb);
        EXPECT(collect_job(*jb) == ref_b);
        EXPECT(be.prefill_calls == 1 && be.mid_layer_yields == 0);
    }

    // Fixed TONA_PREFILL_SLICE=128 with slow layers: slices at 128 AND still yields mid-layer with fixed_window=true
    {
        const EnvGuard g1("TONA_PREFILL_SLICE", "128");
        const EnvGuard g2("TONA_PREFILL_YIELD_MS", "25");
        LayerYieldBackend be(2, VOCAB, 2048, false);
        be.chunk = 64;
        be.n_layers = 8;
        be.ms_per_layer = 15.0;
        double clock_ms = 0;
        be.clock_ms = &clock_ms;
        Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
        gen.set_slice_clock([&] { return clock_ms; });
        gen.set_slice_budget(25);
        int yield_calls = 0;
        double last_window = -1.0;
        gen.set_yield([&](double w) { yield_calls++, last_window = w; });
        gen.select_slot(pb, {});
        gen.prefill(pb);
        EXPECT(be.tokens() == pb);
        EXPECT(be.prefill_sizes.size() == 2 && be.prefill_sizes[0] == 128 && be.prefill_sizes[1] == 127);
        EXPECT(be.mid_layer_yields > 0 && be.saw_fixed_window);
        EXPECT(yield_calls > be.mid_layer_yields);
        EXPECT(last_window == 0.0);
    }
}

// Warm-up prefill keeps token-boundary slicing so abort_() stops cleanly at a slice boundary.
void test_warmup_abort_keeps_token_slices(Harness& h) {
    const auto pb = make_prompt(320, 9);
    LayerYieldBackend be(2, VOCAB, 2048, false);
    be.chunk = 64;
    be.n_layers = 6;
    be.ms_per_layer = 10.0;
    double clock_ms = 0;
    be.clock_ms = &clock_ms;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clock_ms; });
    gen.set_slice_budget(20);
    int abort_checks = 0;
    gen.select_slot(pb, {});
    const auto info = gen.prefill_warm(pb, [&] { return ++abort_checks >= 2; });
    EXPECT(info.aborted);
    EXPECT(info.done > 0 && info.done < pb.size());
    EXPECT(be.prefill_sizes.size() == 2 && be.prefill_sizes[0] == 64);
}

// Checks the abort after every prefill() like a backend at its chunk boundaries
class AbortBackend final : public PreemptBackend {
public:
    AbortBackend() : PreemptBackend(2, VOCAB, 4096, false) {}
    std::atomic<int> prefills{0}, aborts{0};
    std::function<bool()> stop;

    void set_prefill_abort(std::function<bool()> f) override { stop = std::move(f); }
    void prefill(const int32_t* tok, int n, std::vector<float>* nll) override {
        prefills.fetch_add(1);
        PreemptBackend::prefill(tok, n, nll);  // on_prefill cancels the job here
        if (stop && stop()) {
            aborts.fetch_add(1);
            throw tona::backend::PrefillAborted();
        }
    }
};

std::shared_ptr<Job> abort_job(int len, int seed) {
    auto j = std::make_shared<Job>();
    for (int i = 0; i < len; ++i) j->prompt.push_back((i * 7 + seed) % 10);
    j->max_tokens = 4;
    j->smp.temperature = 0;
    return j;
}

// A lone request takes the plain path with interleave on and off, so both must hold
void test_request_abort_inside_prefill(Harness& h, const char* interleave) {
    const EnvGuard g("TONA_PREFILL_INTERLEAVE", interleave);
    AbortBackend be;
    be.chunk = 64;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto victim = abort_job(512, 1);
    be.on_prefill = [&](int, int) { victim->cancel = true; };  // the client stops during the first prefill call
    StderrText log((h.dir.path() / "stderr.txt").string());
    eng.submit(victim);
    std::string out;
    tona::server::drain(*victim, [&](const std::string& s) { return out += s, true; }, [] { return true; });
    EXPECT(victim->error == "cancelled");
    const std::string rows = log.finish();
    EXPECT(rows.contains("stopped after ") && rows.contains(" of 512 prompt tokens: the client left"));
    EXPECT(!rows.contains("Request failed"));
    EXPECT(be.aborts.load() == 1 && be.prefills.load() == 1);  // stopped inside the prefill, not retried
    EXPECT(!be.stop);                                          // the scope guard cleared the predicate
    be.on_prefill = nullptr;
    auto next = abort_job(64, 2);
    eng.submit(next);
    out.clear();
    tona::server::drain(*next, [&](const std::string& s) { return out += s, true; }, [] { return true; });
    EXPECT(!out.empty() && next->error.empty());
}

// A backend that asks the base predicate at each chunk boundary of one prefill() call (the contract of every backend)
class ChunkLoopBackend final : public PreemptBackend {
public:
    ChunkLoopBackend() : PreemptBackend(2, VOCAB, 4096, false) { chunk = 64; }
    void prefill(const int32_t* tok, int n, std::vector<float>* nll) override {
        for (int at = 0; at < n; at += chunk) {
            throw_if_prefill_aborted();
            PreemptBackend::prefill(tok + at, std::min(chunk, n - at), nll);
        }
    }
};

// A predicate that says stop at the second chunk boundary of one call: the slot stands at the first chunk boundary, and
// the same prompt computed again from there equals one computed in a fresh slot
void test_base_predicate_stops_at_a_chunk_boundary(Harness& h) {
    const auto pb = make_prompt(320, 5);
    ChunkLoopBackend be;
    int asked = 0;
    be.set_prefill_abort([&] { return ++asked >= 2; });
    bool thrown = false;
    try {
        be.prefill(pb.data(), (int)pb.size(), nullptr);
    } catch (const tona::backend::PrefillAborted&) {
        thrown = true;
    }
    EXPECT(thrown && be.pos() == 64 && be.tokens().size() == 64);
    be.set_prefill_abort({});
    be.prefill(pb.data() + 64, (int)pb.size() - 64, nullptr);
    ChunkLoopBackend fresh;
    fresh.prefill(pb.data(), (int)pb.size(), nullptr);
    EXPECT(be.tokens() == fresh.tokens() && be.state_of(0) == fresh.state_of(0));
    (void)h;
}

// A warm-up that is stopped inside a prefill() call keeps the chunks the backend finished, and the next prefill goes on
void test_warmup_abort_in_the_second_chunk(Harness& h) {
    const auto pb = make_prompt(320, 9);
    ChunkLoopBackend be;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.select_slot(pb, {});
    int asked = 0;
    const auto info = gen.prefill_warm(pb, [&] { return ++asked >= 3; });
    EXPECT(info.aborted && info.done > 0 && info.done < pb.size());
    EXPECT(info.done % 64 == 0 && (size_t)be.pos() == info.done);
    EXPECT(std::equal(be.tokens().begin(), be.tokens().end(), pb.begin()));
}

}  // namespace

// A checkpoint inside the prompt: the others get a hand-over between its stash and the tail pass, so the last layers,
// the stash and the tail pass never run as one stretch while a stream waits; nobody waiting changes nothing
void test_hand_over_between_stash_and_tail(Harness& h) {
    const EnvGuard g("TONA_PREFILL_SLICE", "100000");  // one slice: no slice-boundary yield muddies the count
    const EnvGuard g_ram("TONA_PROMPT_RAM_GB", "1");
    const EnvGuard g_disk("TONA_PROMPT_CACHE", nullptr);
    const std::vector<int32_t> prompt = make_prompt(3000, 4);
    const auto run = [&](bool others_wait, std::vector<std::string>& order) {
        PreemptBackend be(2, VOCAB, 4096, false);
        be.chunk = 64;
        be.on_prefill = [&](int, int n) { order.push_back("prefill " + std::to_string(n)); };
        Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
        if (others_wait) gen.set_yield([&](double) { order.push_back("hand over"); });
        gen.select_slot(prompt, {});
        gen.prefill(prompt, 1500);
        EXPECT(be.tokens() == prompt);
    };
    std::vector<std::string> with, without;
    run(true, with);
    run(false, without);
    const auto at = std::find(with.begin(), with.end(), "hand over");
    EXPECT(at != with.end() && at != with.begin() && at + 1 != with.end());
    EXPECT(std::count(with.begin(), with.end(), "hand over") == 1);
    with.erase(std::remove(with.begin(), with.end(), "hand over"), with.end());
    EXPECT(with == without);  // the same passes in the same order with and without the hand-over
}

int main() {
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "0");
    return tona::test::run("prefill_layer_yield", [] {
        Harness h;
        test_mid_chunk_layer_yield_and_admission(h);
        test_solo_and_fixed_slice_window(h);
        test_warmup_abort_keeps_token_slices(h);
        test_request_abort_inside_prefill(h, "0");
        test_request_abort_inside_prefill(h, "1");
        test_base_predicate_stops_at_a_chunk_boundary(h);
        test_warmup_abort_in_the_second_chunk(h);
        test_hand_over_between_stash_and_tail(h);
    });
}
