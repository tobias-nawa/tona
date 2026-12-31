// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Time-budgeted prefill slices (#175) and slice-boundary request admission (#184).
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/cache/run_split.h"
#include "server/engine.h"
#include "server/routes/http_util.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using tona::server::Engine;
using tona::server::Generator;
using tona::server::Job;
using tona::server::SlicePlan;
using tona::test::TempDir;
using tona::test::lc::VOCAB;
using tona::test::lc::write_tiny_bolt;
using tona::test::preempt::PreemptBackend;

namespace {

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

    Harness() : dir("prefill_slice") {
        const std::string path = write_tiny_bolt(dir, "tiny.gguf");
        model = tona::load_model(path);
        tok = std::make_unique<tona::Tokenizer>(model->gguf());
        chat = &tona::server::chat_format(model->chat_family());
    }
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

void test_slice_plan_by_time() {
    SlicePlan p(1000, 2048, 0);
    EXPECT(p.next(100000) == 2048);  // nothing measured: one chunk, which measures
    p.done(2048, 500);               // 4.096 tok/ms
    EXPECT(p.next(100000) == 4096);  // 4096 tokens in 1000 ms, a multiple of the chunk
    p.done(4096, 2000);              // the rate fell to 2.048 tok/ms
    EXPECT(p.next(100000) == 2048);
    p.done(2048, 4000);  // slower than one chunk per budget: never below one chunk
    EXPECT(p.next(100000) == 2048);
    EXPECT(p.next(100) == 100);  // the last slice is what is left
    p.done(3000, 1000);          // 3 tok/ms: 3000 tokens of budget, rounded down to one chunk
    EXPECT(p.next(100000) == 2048);
    p.done(7000, 1000);  // 7 tok/ms: 7000 rounded down to three chunks
    EXPECT(p.next(100000) == 6144);
}

void test_slice_plan_fixed_and_degenerate() {
    SlicePlan fixed(1000, 2048, 3000);
    fixed.done(3000, 1);
    EXPECT(fixed.next(10000) == 3000);  // TONA_PREFILL_SLICE wins over the rate
    EXPECT(fixed.next(10) == 10);
    SlicePlan p(1000, 0, 0);  // a chunk of 0 counts as 1
    EXPECT(p.next(50) == 1);
    p.done(0, 5);
    p.done(10, 0);  // no tokens or no time: the rate stays unmeasured
    EXPECT(p.rate_tok_per_ms() == 0);
    p.done(10, 2);
    EXPECT(p.next(100000) == 5000 && p.rate_tok_per_ms() == 5);
}

// A prefill next to running conversations is cut into slices of about the time budget at the measured rate: the tokens
// reach the backend in the same order and the state equals that of a prefill in one go
void test_generator_sliced_by_time(Harness& h) {
    const std::vector<int32_t> prompt = make_prompt(1500, 3);
    double clock_ms = 0;
    std::vector<int> slices;
    int done = 0;
    PreemptBackend be(1, VOCAB, 2048, false);
    be.chunk = 64;
    be.on_prefill = [&](int, int n) {
        slices.push_back(n);
        for (int i = 0; i < n; i++) clock_ms += done++ < 600 ? 0.5 : 1.0;
    };
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clock_ms; });
    gen.set_slice_budget(100);
    int yields = 0;
    gen.set_yield([&](double) { yields++; });
    gen.select_slot(prompt, {});
    gen.prefill(prompt);
    const std::vector<int> expect_head = {64, 192, 192, 192};  // first one chunk, then 2 tok/ms * 100 ms
    EXPECT(slices.size() > 6 && std::equal(expect_head.begin(), expect_head.end(), slices.begin()));
    for (size_t i = 0; i + 1 < slices.size(); i++) EXPECT(slices[i] % 64 == 0);
    EXPECT(be.tokens() == prompt);
    EXPECT(slices[4] == 128);
    for (size_t i = 5; i + 1 < slices.size(); i++) EXPECT(slices[i] == 64);
    EXPECT(yields == (int)slices.size() - 1);
    PreemptBackend ref(1, VOCAB, 2048, false);
    ref.chunk = 64;
    Generator gen_ref(*h.model, ref, nullptr, *h.tok, *h.chat);
    gen_ref.select_slot(prompt, {});
    gen_ref.prefill(prompt);
    EXPECT(be.tokens() == ref.tokens() && be.state_of(0) == ref.state_of(0));
}

// Active decoder A + long multi-slice prefill B + short request C arriving mid-B: C enters slot 2 at B's slice
// boundary, finishes before B's prefill ends, A keeps decoding, and all three outputs equal their solo runs
void test_admit_short_during_concurrent_prefill(Harness& h) {
    const EnvGuard g1("TONA_PREFILL_SLICE", "0");
    const EnvGuard g2("TONA_PREFILL_YIELD_MS", "20");
    const EnvGuard g3("TONA_PREFILL_SLICE_ADMIT", "1");
    const auto pa = make_prompt(16, 1);
    const auto pb = make_prompt(640, 2);
    const auto pc = make_prompt(16, 5);
    const std::string ref_a = run_solo(h, pa, 80);
    const std::string ref_b = run_solo(h, pb, 12);
    const std::string ref_c = run_solo(h, pc, 8);

    PreemptBackend be(3, VOCAB, 2048, false);
    be.chunk = 64;
    double clock_ms = 0;
    std::atomic<int> b_slices{0}, a_tokens_mid_b{0};
    std::atomic<bool> c_submitted{false}, c_done_mid_b{false}, b_started{false};
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clock_ms; });
    gen.set_slice_budget(20);
    Engine eng(gen, *h.tok);

    auto ja = make_job(pa, 80);
    auto jb = make_job(pb, 12);
    auto jc = make_job(pc, 8);
    be.on_forward = [&](int slot, int64_t pos) {
        if (slot == 0 && pos == 20 && !b_started.exchange(true)) eng.submit(jb);
        if (slot == 0 && b_slices.load() > 0 && !jb->started) a_tokens_mid_b.fetch_add(1);
    };
    be.on_prefill = [&](int slot, int n) {
        clock_ms += 25.0;  // forces 1-chunk slices (64 tokens each) and ~25 ms decode window per slice
        if (slot == 1 && n == 64) {
            const int k = b_slices.fetch_add(1) + 1;
            if (k == 1 && !c_submitted.exchange(true)) eng.submit(jc);
            if (k >= 2 && job_done(*jc)) c_done_mid_b.store(true);
        }
    };
    eng.submit(ja);
    EXPECT(collect_job(*ja) == ref_a);
    EXPECT(collect_job(*jb) == ref_b);
    EXPECT(collect_job(*jc) == ref_c);
    EXPECT(b_slices.load() >= 8);
    EXPECT(a_tokens_mid_b.load() > 0);
    EXPECT(c_done_mid_b.load());
}

// Truly solo prefill on a multi-slot server (nobody active or waiting) runs in one unsliced call (zero solo overhead);
// a burst with a short request already queued behind B slices B and admits C after the first slice
void test_solo_unsliced_and_burst_admit(Harness& h) {
    const EnvGuard g1("TONA_PREFILL_SLICE", "0");
    const EnvGuard g2("TONA_PREFILL_YIELD_MS", "20");
    const EnvGuard g3("TONA_PREFILL_SLICE_ADMIT", "1");
    const auto pb = make_prompt(640, 4);
    const auto pc = make_prompt(16, 6);
    const std::string ref_b = run_solo(h, pb, 10);
    const std::string ref_c = run_solo(h, pc, 8);

    {
        PreemptBackend be(2, VOCAB, 2048, false);
        be.chunk = 64;
        std::atomic<int> prefill_calls{0};
        be.on_prefill = [&](int, int) { prefill_calls.fetch_add(1); };
        Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
        Engine eng(gen, *h.tok);
        auto jb = make_job(pb, 10);
        eng.submit(jb);
        EXPECT(collect_job(*jb) == ref_b);
        EXPECT(prefill_calls.load() == 1);
    }
    {
        PreemptBackend be(2, VOCAB, 2048, false);
        be.chunk = 64;
        double clock_ms = 0;
        std::atomic<int> b_slices{0};
        std::atomic<bool> c_done_mid_b{false};
        Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
        gen.set_slice_clock([&] { return clock_ms; });
        gen.set_slice_budget(20);
        // Gate the engine thread by submitting a short blocker first so B and C are both queued when B starts
        auto j0 = make_job(make_prompt(8, 1), 4);
        auto jb = make_job(pb, 10);
        auto jc = make_job(pc, 8);
        std::atomic<bool> burst_sent{false};
        Engine eng(gen, *h.tok);
        be.on_forward = [&](int slot, int64_t) {
            if (slot == 0 && !burst_sent.exchange(true)) eng.submit(jb), eng.submit(jc);
        };
        be.on_prefill = [&](int, int n) {
            clock_ms += 25.0;
            if (n != 64) return;
            const int k = b_slices.fetch_add(1) + 1;
            if (k >= 2 && job_done(*jc)) c_done_mid_b.store(true);
        };
        eng.submit(j0);
        EXPECT(!collect_job(*j0).empty());
        EXPECT(collect_job(*jb) == ref_b);
        EXPECT(collect_job(*jc) == ref_c);
        EXPECT(b_slices.load() >= 8);
        EXPECT(c_done_mid_b.load());
    }
}

// Higher-priority auxiliary request (> slice_floor) and long cache-hit follow-up (prompt > slice_floor, new tokens <=
// slice_floor) both enter a free slot at a subagent prefill's slice boundary next to an active main stream
void test_admit_priority_and_cached_followup(Harness& h) {
    const EnvGuard g1("TONA_PREFILL_SLICE", "0");
    const EnvGuard g2("TONA_PREFILL_YIELD_MS", "20");
    const EnvGuard g3("TONA_PREFILL_SLICE_ADMIT", "1");
    const auto base = make_prompt(140, 8);
    auto followup = base;
    for (int i = 0; i < 12; i++) followup.push_back((i + 3) % 10);
    const auto p_act = make_prompt(16, 1);
    const auto p_sub = make_prompt(640, 9);
    const auto p_aux =
        make_prompt(160, 2);  // > slice_floor (64), admitted because auxiliary outranks subagent and main
    const std::string ref_act = run_solo(h, p_act, 80);
    const std::string ref_sub = run_solo(h, p_sub, 8);
    const std::string ref_aux = run_solo(h, p_aux, 6);
    const std::string ref_fup = run_solo(h, followup, 6);

    PreemptBackend be(4, VOCAB, 2048, false);
    be.chunk = 64;
    double clock_ms = 0;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clock_ms; });
    gen.set_slice_budget(20);
    Engine eng(gen, *h.tok);

    // Seed slot 0 with `base` so `followup` has only 12 uncached tokens (<= slice_floor 64)
    auto j_seed = make_job(base, 4);
    eng.submit(j_seed);
    EXPECT(!collect_job(*j_seed).empty());

    std::atomic<int> sub_slices{0};
    std::atomic<bool> sub_sent{false}, submitted{false}, aux_done_mid{false}, fup_done_mid{false};
    auto j_act = make_job(p_act, 80, "main");
    auto j_sub = make_job(p_sub, 8, "subagent");
    auto j_aux = make_job(p_aux, 6, "auxiliary");
    auto j_fup = make_job(followup, 6, "main");
    be.on_forward = [&](int, int64_t pos) {
        if (pos == 20 && !sub_sent.exchange(true)) eng.submit(j_sub);
    };
    be.on_prefill = [&](int, int n) {
        clock_ms += 25.0;
        if (n != 64) return;
        const int k = sub_slices.fetch_add(1) + 1;
        if (k == 1 && !submitted.exchange(true)) eng.submit(j_aux), eng.submit(j_fup);
        if (k >= 2 && job_done(*j_aux)) aux_done_mid.store(true);
        if (k >= 2 && job_done(*j_fup)) fup_done_mid.store(true);
    };
    eng.submit(j_act);
    EXPECT(collect_job(*j_act) == ref_act);
    EXPECT(collect_job(*j_sub) == ref_sub);
    EXPECT(collect_job(*j_aux) == ref_aux);
    EXPECT(collect_job(*j_fup) == ref_fup);
    EXPECT(aux_done_mid.load());
    EXPECT(fup_done_mid.load());
}

// Cold long equal-prio request D waits behind B (non-reentrant, no un-sliced stall), short C queued after D still
// admits, and a cancelled waiting request closes cleanly
void test_admit_guards(Harness& h) {
    const auto pa = make_prompt(16, 5);
    const auto pb = make_prompt(640, 3);
    const auto pd = make_prompt(240, 7);  // cold, > slice_floor (64), same prio as B -> must NOT enter B's yield
    const auto pc = make_prompt(16, 1);
    const std::string ref_a = run_solo(h, pa, 80);
    const std::string ref_b = run_solo(h, pb, 8);
    const std::string ref_d = run_solo(h, pd, 6);
    const std::string ref_c = run_solo(h, pc, 6);

    const EnvGuard g1("TONA_PREFILL_SLICE", "0");
    const EnvGuard g2("TONA_PREFILL_YIELD_MS", "20");
    const EnvGuard g3("TONA_PREFILL_SLICE_ADMIT", "1");
    PreemptBackend be(4, VOCAB, 2048, false);
    be.chunk = 64;
    double clock_ms = 0;
    std::atomic<int> b_slices{0};
    std::atomic<bool> b_sent{false}, queued{false}, c_done_mid{false}, d_started_mid{false}, cancel_done_mid{false};
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clock_ms; });
    gen.set_slice_budget(20);
    Engine eng(gen, *h.tok);

    auto ja = make_job(pa, 80);
    auto jb = make_job(pb, 8);
    auto jd = make_job(pd, 6);
    auto jc = make_job(pc, 6);
    auto jx = make_job(make_prompt(240, 4), 4);
    jx->cancel = true;
    be.on_forward = [&](int slot, int64_t pos) {
        if (slot == 0 && pos == 20 && !b_sent.exchange(true)) eng.submit(jb);
    };
    be.on_prefill = [&](int slot, int n) {
        clock_ms += 25.0;
        if (slot != 1 || n != 64) return;
        const int k = b_slices.fetch_add(1) + 1;
        if (k == 1 && !queued.exchange(true)) eng.submit(jd), eng.submit(jx), eng.submit(jc);
        if (k >= 2 && job_done(*jc)) c_done_mid.store(true);
        if (k >= 2 && job_done(*jx)) cancel_done_mid.store(true);
        if (jd->live_state.load() != 0) d_started_mid.store(true);
    };
    eng.submit(ja);
    EXPECT(collect_job(*ja) == ref_a);
    EXPECT(collect_job(*jb) == ref_b);
    EXPECT(collect_job(*jd) == ref_d);
    EXPECT(collect_job(*jc) == ref_c);
    EXPECT(collect_job(*jx).empty() && jx->error == "cancelled");
    EXPECT(c_done_mid.load() && cancel_done_mid.load());
    EXPECT(!d_started_mid.load());  // cold long D waited for B's prefill instead of running un-sliced
}

// TONA_PREFILL_SLICE_ADMIT=0 disables slice-boundary admission even while B slices next to active A
void test_admit_kill_switch(Harness& h) {
    const auto pa = make_prompt(16, 5);
    const auto pb = make_prompt(640, 3);
    const auto pc = make_prompt(16, 1);
    const std::string ref_a = run_solo(h, pa, 80);
    const std::string ref_b = run_solo(h, pb, 8);
    const std::string ref_c = run_solo(h, pc, 6);

    const EnvGuard g1("TONA_PREFILL_SLICE", "0");
    const EnvGuard g2("TONA_PREFILL_YIELD_MS", "20");
    const EnvGuard g3("TONA_PREFILL_SLICE_ADMIT", "0");
    PreemptBackend be(3, VOCAB, 2048, false);
    be.chunk = 64;
    double clock_ms = 0;
    std::atomic<int> b_slices{0};
    std::atomic<bool> b_sent{false}, queued{false}, c_started_mid{false};
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clock_ms; });
    gen.set_slice_budget(20);
    Engine eng(gen, *h.tok);

    auto ja = make_job(pa, 80);
    auto jb = make_job(pb, 8);
    auto jc = make_job(pc, 6);
    be.on_forward = [&](int slot, int64_t pos) {
        if (slot == 0 && pos == 20 && !b_sent.exchange(true)) eng.submit(jb);
    };
    be.on_prefill = [&](int slot, int n) {
        clock_ms += 25.0;
        if (slot != 1 || n != 64) return;
        if (b_slices.fetch_add(1) == 0 && !queued.exchange(true)) eng.submit(jc);
        if (jc->live_state.load() != 0) c_started_mid.store(true);
    };
    eng.submit(ja);
    EXPECT(collect_job(*ja) == ref_a);
    EXPECT(collect_job(*jb) == ref_b);
    EXPECT(collect_job(*jc) == ref_c);
    EXPECT(b_slices.load() >= 8);
    EXPECT(!c_started_mid.load());
}

// Full slots (seqs=2 with active A + prefilling B): waiting short request C waits safely until a slot frees
void test_admit_capacity_full(Harness& h) {
    const EnvGuard g1("TONA_PREFILL_SLICE", "0");
    const EnvGuard g2("TONA_PREFILL_YIELD_MS", "20");
    const EnvGuard g3("TONA_PREFILL_SLICE_ADMIT", "1");
    const auto pa = make_prompt(16, 1);
    const auto pb = make_prompt(640, 2);
    const auto pc = make_prompt(16, 5);
    const std::string ref_a = run_solo(h, pa, 80);
    const std::string ref_b = run_solo(h, pb, 10);
    const std::string ref_c = run_solo(h, pc, 6);

    PreemptBackend be(2, VOCAB, 2048, false);
    be.chunk = 64;
    double clock_ms = 0;
    std::atomic<int> b_slices{0};
    std::atomic<bool> b_started{false}, c_submitted{false}, c_started_while_full{false};
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clock_ms; });
    gen.set_slice_budget(20);
    Engine eng(gen, *h.tok);

    auto ja = make_job(pa, 80);
    auto jb = make_job(pb, 10);
    auto jc = make_job(pc, 6);
    be.on_forward = [&](int slot, int64_t pos) {
        if (slot == 0 && pos == 20 && !b_started.exchange(true)) eng.submit(jb);
    };
    be.on_prefill = [&](int slot, int n) {
        clock_ms += 25.0;
        if (slot != 1 || n != 64) return;
        const int k = b_slices.fetch_add(1) + 1;
        if (k == 1 && !c_submitted.exchange(true)) eng.submit(jc);
        if (!job_done(*ja) && jc->live_state.load() != 0) c_started_while_full.store(true);
    };
    eng.submit(ja);
    EXPECT(collect_job(*ja) == ref_a);
    EXPECT(collect_job(*jb) == ref_b);
    EXPECT(collect_job(*jc) == ref_c);
    EXPECT(!c_started_while_full.load());
}

}  // namespace

int main() {
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "0");
    return tona::test::run("prefill_slice", [] {
        test_slice_plan_by_time();
        test_slice_plan_fixed_and_degenerate();
        Harness h;
        test_generator_sliced_by_time(h);
        test_admit_short_during_concurrent_prefill(h);
        test_solo_unsliced_and_burst_admit(h);
        test_admit_priority_and_cached_followup(h);
        test_admit_guards(h);
        test_admit_kill_switch(h);
        test_admit_capacity_full(h);
    });
}
