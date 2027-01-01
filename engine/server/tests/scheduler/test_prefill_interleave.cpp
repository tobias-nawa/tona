// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tests for Issue #3: chunked prefill / decode interleaving across concurrent agents, TTFT reduction vs serial
// prefill, active decoder continuity, TONA_DETERMINISTIC=1 bit-exact equivalence, mid-prefill cancellation cleanup,
// and stash-backed rotation when concurrent agents exceed GPU slots.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/routes/http_util.h"
#include "server/scheduler/prefill_interleave.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using tona::server::Engine;
using tona::server::Generator;
using tona::server::interleave_decode_window_ms;
using tona::server::interleave_slice_budget_ms;
using tona::server::Job;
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
        v ? tona::test::set_env(k, v) : tona::test::unset_env(k);
    }
    ~EnvGuard() { had ? tona::test::set_env(key.c_str(), old_val.c_str()) : tona::test::unset_env(key.c_str()); }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
};

struct Harness {
    TempDir dir;
    std::unique_ptr<tona::ModelBase> model;
    std::unique_ptr<tona::Tokenizer> tok;
    const tona::server::ChatFormat* chat = nullptr;

    Harness() : dir("prefill_interleave") {
        const std::string path = write_tiny_bolt(dir, "tiny.gguf");
        model = tona::load_model(path);
        tok = std::make_unique<tona::Tokenizer>(model->gguf());
        chat = &tona::server::chat_format(model->chat_family());
    }
};

std::vector<int32_t> make_prompt(int len, int seed) {
    std::vector<int32_t> p;
    p.reserve(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) p.push_back((i * 7 + seed) % 10);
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

#include "server/tests/scheduler/prefill_priority_case.h"

std::string run_solo(Harness& h, const std::vector<int32_t>& prompt, int max_tok) {
    PreemptBackend be(1, VOCAB, 4096, false);
    be.chunk = 64;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto j = make_job(prompt, max_tok);
    eng.submit(j);
    const std::string out = collect_job(*j);
    EXPECT(j->error.empty() && j->out_tokens == max_tok);
    return out;
}

struct BurstResult {
    std::vector<std::string> outputs;
    std::vector<double> ttft_ms;
    std::vector<int> prefill_slot_order;
};

BurstResult run_burst(Harness& h, const std::vector<std::vector<int32_t>>& prompts, int max_tok, int seqs,
                      bool interleave) {
    const EnvGuard g_int("TONA_PREFILL_INTERLEAVE", interleave ? "1" : "0");
    const EnvGuard g_sl("TONA_PREFILL_SLICE", "0");
    const EnvGuard g_ym("TONA_PREFILL_YIELD_MS", "20");
    const EnvGuard g_sa("TONA_PREFILL_SLICE_ADMIT", "0");

    PreemptBackend be(seqs, VOCAB, 4096, false);
    be.chunk = 64;
    std::atomic<double> clock_ms{0.0};
    BurstResult res;
    res.outputs.resize(prompts.size());
    res.ttft_ms.assign(prompts.size(), -1.0);
    std::mutex log_mu;

    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clock_ms.load(); });
    gen.set_slice_budget(20);
    Engine eng(gen, *h.tok);

    // Gate engine with a tiny blocker so all burst agents are queued together before the wave begins.
    auto gate = make_job(make_prompt(8, 99), 4);
    std::vector<std::shared_ptr<Job>> jobs;
    jobs.reserve(prompts.size());
    for (const auto& p : prompts) jobs.push_back(make_job(p, max_tok));
    std::atomic<bool> burst_sent{false};

    be.on_prefill = [&](int slot, int n) {
        clock_ms.store(clock_ms.load() + 25.0);
        if (burst_sent.load() && n >= 64) {
            std::lock_guard lk(log_mu);
            res.prefill_slot_order.push_back(slot);
        }
    };
    be.on_forward = [&](int slot, int64_t pos) {
        clock_ms.store(clock_ms.load() + 2.0);
        if (slot == 0 && !burst_sent.exchange(true)) {
            for (const auto& j : jobs) eng.submit(j);
        }
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (res.ttft_ms[i] < 0.0 && jobs[i]->started && pos >= static_cast<int64_t>(prompts[i].size())) {
                res.ttft_ms[i] = clock_ms.load();
            }
        }
    };

    eng.submit(gate);
    EXPECT(!collect_job(*gate).empty());
    for (size_t i = 0; i < jobs.size(); ++i) {
        res.outputs[i] = collect_job(*jobs[i]);
        EXPECT(jobs[i]->error.empty() && jobs[i]->out_tokens == max_tok);
    }
    return res;
}

int count_slot_switches(const std::vector<int>& order) {
    int sw = 0;
    for (size_t i = 1; i < order.size(); ++i)
        if (order[i] != order[i - 1]) ++sw;
    return sw;
}

void test_budget_and_decode_window_formulas() {
    const double b2 = interleave_slice_budget_ms(1000.0, false, 1, 1);
    const double b4 = interleave_slice_budget_ms(1000.0, false, 0, 4);
    const double b8 = interleave_slice_budget_ms(1000.0, false, 4, 4);
    EXPECT(b2 >= 249.0 && b2 <= 250.0);
    EXPECT(b4 < b2 && b4 >= 100.0);
    EXPECT(b8 >= 100.0 && b8 <= b4);

    // Explicit TONA_PREFILL_YIELD_MS is respected as ceiling.
    EXPECT(interleave_slice_budget_ms(20.0, true, 1, 1) == 20.0);
    const double exp4 = interleave_slice_budget_ms(100.0, true, 0, 4);
    EXPECT(exp4 >= 49.0 && exp4 <= 51.0);

    EXPECT(interleave_decode_window_ms(40.0, 20.0, 0, 2) == 0.0);
    const double w11 = interleave_decode_window_ms(40.0, 20.0, 1, 1);
    const double w14 = interleave_decode_window_ms(40.0, 20.0, 1, 4);
    EXPECT(w11 == 40.0 && w14 == 10.0);
}

void test_two_and_four_concurrent_agents_ttft(Harness& h) {
    // 2 concurrent agents: long A (640 tok) + medium B (192 tok).
    {
        const std::vector<std::vector<int32_t>> ps = {make_prompt(640, 1), make_prompt(192, 2)};
        const BurstResult serial = run_burst(h, ps, 8, 2, false);
        const BurstResult inter = run_burst(h, ps, 8, 2, true);
        EXPECT(inter.outputs == serial.outputs);
        EXPECT(count_slot_switches(inter.prefill_slot_order) >= 4);
        EXPECT(count_slot_switches(serial.prefill_slot_order) == 1);
        EXPECT(inter.ttft_ms[1] < serial.ttft_ms[1]);  // B finishes much sooner under interleaving
    }
    // 4 concurrent agents: [640, 192, 640, 192] tokens on 4 slots.
    {
        const std::vector<std::vector<int32_t>> ps = {
            make_prompt(640, 3),
            make_prompt(192, 4),
            make_prompt(640, 5),
            make_prompt(192, 6),
        };
        const BurstResult serial = run_burst(h, ps, 8, 4, false);
        const BurstResult inter = run_burst(h, ps, 8, 4, true);
        EXPECT(inter.outputs == serial.outputs);
        EXPECT(count_slot_switches(inter.prefill_slot_order) >= 12);
        EXPECT(inter.ttft_ms[3] < serial.ttft_ms[3]);  // Agent 4's TTFT drops significantly vs serial
    }
}

void test_active_decoder_plus_arriving_prefillers(Harness& h) {
    const EnvGuard g_int("TONA_PREFILL_INTERLEAVE", "1");
    const EnvGuard g_sl("TONA_PREFILL_SLICE", "0");
    const EnvGuard g_ym("TONA_PREFILL_YIELD_MS", "20");

    const auto pa = make_prompt(16, 1);
    const auto pb = make_prompt(512, 2);
    const auto pc = make_prompt(512, 3);
    const std::string ref_a = run_solo(h, pa, 80);
    const std::string ref_b = run_solo(h, pb, 10);
    const std::string ref_c = run_solo(h, pc, 10);

    PreemptBackend be(3, VOCAB, 4096, false);
    be.chunk = 64;
    std::atomic<double> clock_ms{0.0};
    std::atomic<bool> burst_sent{false};
    std::atomic<int> a_decode_mid_prefill{0};
    std::vector<int> pf_slots;
    std::mutex mu;

    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clock_ms.load(); });
    gen.set_slice_budget(20);
    Engine eng(gen, *h.tok);

    auto ja = make_job(pa, 80);
    auto jb = make_job(pb, 10);
    auto jc = make_job(pc, 10);

    be.on_forward = [&](int slot, int64_t pos) {
        if (slot == 0 && pos == 20 && !burst_sent.exchange(true)) {
            eng.submit(jb);
            eng.submit(jc);
        }
        if (slot == 0 && burst_sent.load() && (!jb->started || !jc->started)) a_decode_mid_prefill.fetch_add(1);
    };
    be.on_prefill = [&](int slot, int n) {
        clock_ms.store(clock_ms.load() + 25.0);
        if (n >= 64 && slot != 0) {
            std::lock_guard lk(mu);
            pf_slots.push_back(slot);
        }
    };

    eng.submit(ja);
    EXPECT(collect_job(*ja) == ref_a);
    EXPECT(collect_job(*jb) == ref_b);
    EXPECT(collect_job(*jc) == ref_c);
    EXPECT(a_decode_mid_prefill.load() >= 4);    // A kept streaming between B and C prefill slices
    EXPECT(count_slot_switches(pf_slots) >= 6);  // B and C interleaved their chunks fairly
}

void test_deterministic_bit_exact_equivalence(Harness& h) {
    const EnvGuard g_det("TONA_DETERMINISTIC", "1");
    // Shared 256-token system prompt + distinct suffixes (exercises #552 shared KV prefix + checkpoints too).
    const std::vector<int32_t> sys = make_prompt(256, 7);
    std::vector<std::vector<int32_t>> ps;
    for (int i = 0; i < 4; ++i) {
        std::vector<int32_t> p = sys;
        const auto suf = make_prompt(192 + i * 64, 20 + i);
        p.insert(p.end(), suf.begin(), suf.end());
        ps.push_back(std::move(p));
    }
    const BurstResult serial = run_burst(h, ps, 12, 4, false);
    const BurstResult inter = run_burst(h, ps, 12, 4, true);
    EXPECT(inter.outputs == serial.outputs);
    for (size_t i = 0; i < ps.size(); ++i) EXPECT(inter.outputs[i] == run_solo(h, ps[i], 12));
}

void test_cancel_mid_interleaved_prefill_cleanup(Harness& h) {
    const EnvGuard g_int("TONA_PREFILL_INTERLEAVE", "1");
    const EnvGuard g_sl("TONA_PREFILL_SLICE", "0");
    const EnvGuard g_ym("TONA_PREFILL_YIELD_MS", "20");

    const auto pa = make_prompt(512, 1);
    const auto pb = make_prompt(512, 2);
    const auto pc = make_prompt(512, 3);
    const std::string ref_a = run_solo(h, pa, 8);
    const std::string ref_c = run_solo(h, pc, 8);

    PreemptBackend be(3, VOCAB, 4096, false);
    be.chunk = 64;
    std::atomic<double> clock_ms{0.0};
    std::atomic<int> b_chunks{0};
    std::atomic<bool> wave_sent{false};

    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clock_ms.load(); });
    gen.set_slice_budget(20);
    Engine eng(gen, *h.tok);

    auto gate = make_job(make_prompt(8, 10), 4);
    auto ja = make_job(pa, 8);
    auto jb = make_job(pb, 8);
    auto jc = make_job(pc, 8);
    auto jx = make_job(make_prompt(256, 9), 8);
    jx->cancel = true;

    be.on_forward = [&](int slot, int64_t) {
        if (slot == 0 && !wave_sent.exchange(true)) {
            eng.submit(ja);
            eng.submit(jb);
            eng.submit(jc);
            eng.submit(jx);
        }
    };
    be.on_prefill = [&](int slot, int n) {
        clock_ms.store(clock_ms.load() + 25.0);
        if (wave_sent.load() && slot == 1 && n == 64 && b_chunks.fetch_add(1) == 1) jb->cancel = true;
    };

    eng.submit(gate);
    EXPECT(!collect_job(*gate).empty());
    EXPECT(collect_job(*ja) == ref_a);
    EXPECT(collect_job(*jc) == ref_c);
    EXPECT(collect_job(*jb).empty() && jb->error == "cancelled");
    EXPECT(collect_job(*jx).empty() && jx->error == "cancelled");

    // Follow-up wave occupying all 3 slots proves zero leaked slots or prefilling_slots_.
    auto f1 = make_job(make_prompt(128, 11), 6);
    auto f2 = make_job(make_prompt(128, 12), 6);
    auto f3 = make_job(make_prompt(128, 13), 6);
    eng.submit(f1);
    eng.submit(f2);
    eng.submit(f3);
    EXPECT(!collect_job(*f1).empty() && f1->error.empty());
    EXPECT(!collect_job(*f2).empty() && f2->error.empty());
    EXPECT(!collect_job(*f3).empty() && f3->error.empty());
}

void test_stash_rotation_when_agents_exceed_slots(Harness& h) {
    const EnvGuard g_int("TONA_PREFILL_INTERLEAVE", "1");
    const EnvGuard g_sl("TONA_PREFILL_SLICE", "0");
    const EnvGuard g_ym("TONA_PREFILL_YIELD_MS", "20");

    // 3 long agents (1280 tok each) on a 2-slot stash-capable backend: exercises stash_prefill_progress + resume.
    const std::vector<std::vector<int32_t>> ps = {make_prompt(1280, 1), make_prompt(1280, 2), make_prompt(1280, 3)};
    std::vector<std::string> refs;
    refs.reserve(ps.size());
    for (const auto& p : ps) refs.push_back(run_solo(h, p, 8));

    PreemptBackend be(2, VOCAB, 4096, true);
    be.chunk = 64;
    std::atomic<double> clock_ms{0.0};
    std::atomic<bool> wave_sent{false};

    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clock_ms.load(); });
    gen.set_slice_budget(20);
    Engine eng(gen, *h.tok);

    auto gate = make_job(make_prompt(8, 50), 4);
    std::vector<std::shared_ptr<Job>> jobs;
    jobs.reserve(ps.size());
    for (const auto& p : ps) jobs.push_back(make_job(p, 8));

    be.on_forward = [&](int slot, int64_t) {
        if (slot == 0 && !wave_sent.exchange(true)) {
            for (const auto& j : jobs) eng.submit(j);
        }
    };
    be.on_prefill = [&](int, int) { clock_ms.store(clock_ms.load() + 100.0); };

    eng.submit(gate);
    EXPECT(!collect_job(*gate).empty());
    size_t resumed_tokens = 0;
    for (size_t i = 0; i < jobs.size(); ++i) {
        EXPECT(collect_job(*jobs[i]) == refs[i]);
        EXPECT(jobs[i]->error.empty());
        resumed_tokens = std::max(resumed_tokens, jobs[i]->info.reused);
    }
    EXPECT(be.stash_calls.load() >= 1 && be.unstash_calls.load() >= 1);
    EXPECT(resumed_tokens >= 448);
}

void test_cache_hit_checkpoints_errors_and_shutdown(Harness& h) {
    const EnvGuard g_int("TONA_PREFILL_INTERLEAVE", "1");
    const EnvGuard g_sl("TONA_PREFILL_SLICE", "0");
    const EnvGuard g_ym("TONA_PREFILL_YIELD_MS", "20");

    // 1. Exact cache hit + fork checkpoint + oversized prompt error + transient step_prefill throw + retry.
    PreemptBackend be(3, VOCAB, 4096, false);
    be.chunk = 64;
    std::atomic<double> clock_ms{0.0};
    std::atomic<bool> threw_once{false};
    std::atomic<bool> wave_sent{false};

    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clock_ms.load(); });
    gen.set_slice_budget(20);
    Engine eng(gen, *h.tok);

    // Seed a 900-token prefix so a concurrent forked prompt triggers a fork checkpoint (slow rate lowers fork_min).
    const std::vector<int32_t> seed_p = make_prompt(900, 3);
    be.on_prefill = [&](int, int) { clock_ms.store(clock_ms.load() + 180.0); };
    auto j_seed = make_job(seed_p, 4);
    eng.submit(j_seed);
    EXPECT(!collect_job(*j_seed).empty());

    std::vector<int32_t> forked = seed_p;
    forked[700] = (forked[700] + 1) % 10;  // diverges at 700 -> fork_min <= 512 creates a checkpoint at 684
    const std::string ref_fork = run_solo(h, forked, 6);

    auto gate = make_job(make_prompt(8, 70), 4);
    auto j_hit = make_job(seed_p, 6);
    auto j_fork = make_job(forked, 6);
    auto j_bad = make_job({}, 4);  // empty prompt -> caught cleanly in admit_interleaved_prefills
    be.on_forward = [&](int, int64_t) {
        if (!wave_sent.exchange(true)) {
            eng.submit(j_hit);
            eng.submit(j_fork);
            eng.submit(j_bad);
        }
    };
    be.on_prefill = [&](int slot, int) {
        clock_ms.store(clock_ms.load() + 180.0);
        if (wave_sent.load() && slot >= 0 && !threw_once.exchange(true)) throw std::runtime_error("injected slice err");
    };
    eng.submit(gate);
    EXPECT(!collect_job(*gate).empty());
    EXPECT(!collect_job(*j_hit).empty() && j_hit->error.empty());
    EXPECT(collect_job(*j_fork) == ref_fork && j_fork->error.empty());
    EXPECT(collect_job(*j_bad).empty() && !j_bad->error.empty());

    // 2. Shutdown mid-interleaved-prefill invokes cleanup_prefills() cleanly without hanging.
    PreemptBackend be2(2, VOCAB, 4096, false);
    be2.chunk = 64;
    std::atomic<double> clk2{0.0};
    std::atomic<unsigned> slots_seen{0};  // bit n: a prefill slice of slot n has run
    Generator gen2(*h.model, be2, nullptr, *h.tok, *h.chat);
    gen2.set_slice_clock([&] { return clk2.load(); });
    gen2.set_slice_budget(20);
    auto j1 = make_job(make_prompt(1024, 1), 8);
    auto j2 = make_job(make_prompt(1024, 2), 8);
    auto is_done = [](Job& j) {
        std::lock_guard lk(j.mu);
        return j.done;
    };
    {
        Engine eng2(gen2, *h.tok);
        be2.on_prefill = [&](int slot, int) {
            clk2.store(clk2.load() + 25.0);
            if (slot >= 0 && slot < 2) slots_seen.fetch_or(1u << slot);
        };
        eng2.submit(j1);
        eng2.submit(j2);
        // Both jobs must be in the prefill list when the engine stops: cleanup_prefills() closes only those. A job
        // still in the queue is not its business, and on a busy machine the second one is admitted a few slices later.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (slots_seen.load() != 3u && !is_done(*j1) && !is_done(*j2) && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
    }  // ~Engine triggers cleanup_prefills()
    EXPECT(is_done(*j1) && is_done(*j2));
}

}  // namespace

int main() {
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "0");
    return tona::test::run("prefill_interleave", [] {
        test_budget_and_decode_window_formulas();
        Harness h;
        test_two_and_four_concurrent_agents_ttft(h);
        test_active_decoder_plus_arriving_prefillers(h);
        test_deterministic_bit_exact_equivalence(h);
        test_free_slot_goes_to_best_priority(h);
        test_cancel_mid_interleaved_prefill_cleanup(h);
        test_stash_rotation_when_agents_exceed_slots(h);
        test_cache_hit_checkpoints_errors_and_shutdown(h);
    });
}
