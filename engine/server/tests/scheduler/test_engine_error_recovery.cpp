// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Regression tests for Issue #995: idle recalibration lazy-slot avoidance and exception recovery,
// idle housekeeping/loop exception guards, and interleaved prefill backend recovery.
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/routes/http_util.h"
#include "server/scheduler/idle_recal.h"
#include "server/scheduler/prefill_interleave.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

namespace {

using tona::server::Engine;
using tona::server::Generator;
using tona::server::IdleRecalConfig;
using tona::server::IdleRecalibrator;
using tona::server::Job;
using tona::server::PrefillSession;
using tona::server::RecalStepResult;
using tona::server::RecalTarget;
using tona::server::StepOutcome;
using tona::test::TempDir;
using tona::test::lc::VOCAB;
using tona::test::lc::write_tiny_bolt;
using tona::test::preempt::PreemptBackend;

struct EnvGuard {
    std::string key, prev;
    bool had = false;
    EnvGuard(const char* name, const char* val) : key(name) {
        if (const char* old = std::getenv(name)) had = true, prev = old;
        val ? tona::test::set_env(name, val) : tona::test::unset_env(name);
    }
    ~EnvGuard() { had ? tona::test::set_env(key.c_str(), prev.c_str()) : tona::test::unset_env(key.c_str()); }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
};

struct Harness {
    TempDir dir;
    EnvGuard cache_dir;
    std::unique_ptr<tona::ModelBase> model;
    std::unique_ptr<tona::Tokenizer> tok;
    const tona::server::ChatFormat* chat = nullptr;

    Harness()
        : dir("engine_error_recovery"),
          cache_dir("TONA_PASS_COST_CACHE_DIR", (dir.path() / "pass-cache").string().c_str()) {
        const std::string path = write_tiny_bolt(dir, "tiny.gguf");
        model = tona::load_model(path);
        tok = std::make_unique<tona::Tokenizer>(model->gguf());
        chat = &tona::server::chat_format(model->chat_family());
    }
};

class FaultyBackend final : public PreemptBackend {
public:
    FaultyBackend(int n_seqs, uint32_t vocab, int64_t max_ctx = 4096) : PreemptBackend(n_seqs, vocab, max_ctx, false) {
        for (int w = 1; w <= tona::backend::BMAX; ++w) {
            prior_.pass[w] = 50.0 + 10.0 * static_cast<double>(w - 1);
            prior_.multi[w] = 55.0 + 11.0 * static_cast<double>(w - 1);
        }
        prior_.step = 1.5;
        prior_.fill = 2.0;
    }

    std::atomic<int> use_slot_calls{0};
    std::atomic<int> forward_calls{0};
    std::atomic<int> reset_calls{0};
    std::atomic<int> recover_calls{0};
    std::atomic<int> vram_tick_calls{0};
    std::atomic<int> park_req_calls{0};
    std::atomic<int> last_recover_slot{-1};
    std::mutex recover_mu;
    std::vector<int> recover_slots;  // slot() at each recover(), in call order

    std::function<void(int)> on_use_slot;
    std::function<void()> on_forward_err;
    std::function<void()> on_reset;
    std::function<void()> on_recover;
    std::function<bool()> on_vram_tick;
    std::function<bool()> on_take_park_request;

    const tona::backend::PassCosts* pass_costs() const override { return &prior_; }

    void use_slot(int s) override {
        use_slot_calls.fetch_add(1);
        if (on_use_slot) on_use_slot(s);
        PreemptBackend::use_slot(s);
    }

    const float* forward(const int32_t* tok, int nb) override {
        forward_calls.fetch_add(1);
        if (on_forward_err) on_forward_err();
        return PreemptBackend::forward(tok, nb);
    }

    void reset() override {
        reset_calls.fetch_add(1);
        if (on_reset) on_reset();
        PreemptBackend::reset();
    }

    void recover() override {
        recover_calls.fetch_add(1);
        last_recover_slot.store(slot());
        {
            const std::lock_guard<std::mutex> lk(recover_mu);
            recover_slots.push_back(slot());
        }
        if (on_recover) on_recover();
        PreemptBackend::reset();
    }

    bool vram_tick() override {
        vram_tick_calls.fetch_add(1);
        if (on_vram_tick) return on_vram_tick();
        return false;
    }

    bool take_park_request() override {
        park_req_calls.fetch_add(1);
        if (on_take_park_request) return on_take_park_request();
        return PreemptBackend::take_park_request();
    }

private:
    tona::backend::PassCosts prior_;
};

std::vector<int32_t> make_prompt(int len, int seed) {
    std::vector<int32_t> p;
    p.reserve(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) p.push_back((i * 7 + seed) % 10);
    return p;
}

std::shared_ptr<Job> make_job(std::vector<int32_t> prompt, int max_tok) {
    auto j = std::make_shared<Job>();
    j->prompt = std::move(prompt);
    j->max_tokens = max_tok;
    j->smp.temperature = 0;
    return j;
}

std::string collect_job(Job& j) {
    std::string out;
    tona::server::drain(j, [&](const std::string& s) { return out += s, true; }, [] { return true; });
    return out;
}

IdleRecalConfig immediate_recal_cfg() {
    IdleRecalConfig cfg;
    cfg.idle_grace_s = 1.0;
    cfg.recal_interval_s = 10.0;
    cfg.cooldown_s = 1.0;
    cfg.consecutive_rounds = 1;
    cfg.enabled = true;
    cfg.deterministic = false;
    return cfg;
}

void test_idle_recal_skips_inactive_cold_slots(Harness& h) {
    FaultyBackend be(2, VOCAB);
    EXPECT(be.slot_active(0) && !be.slot_active(1));
    // Populate slot 0 so no active slot is empty while slot 1 stays cold/inactive.
    const std::vector<int32_t> tok = {1, 2, 3, 4};
    be.prefill(tok.data(), static_cast<int>(tok.size()), nullptr);
    EXPECT(!be.tokens().empty());

    bool touched_slot1 = false;
    be.on_use_slot = [&](int s) {
        if (s == 1) touched_slot1 = true;
    };

    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    IdleRecalibrator recal(immediate_recal_cfg());
    recal.set_log_stderr(false);
    double clk = 0.0;
    recal.register_target(tona::server::make_pass_cost_recal_target(gen, 0.15, 100.0, [&] { return clk += 10.0; }));
    recal.request_recalibration("pass_cost");

    EXPECT(!recal.tick(0.0, true));
    EXPECT(!recal.tick(5.0, true));
    EXPECT(!be.slot_active(1));
    EXPECT(!touched_slot1);
    EXPECT(be.forward_calls.load() == 0);
    EXPECT(recal.stats().failures == 1);
    EXPECT(be.slot() == 0 && be.tokens() == tok);
}

void test_idle_recal_survives_probe_and_use_slot_exceptions(Harness& h) {
    // 1. forward() throws while probing active empty slot 1; recover() also throws once.
    {
        FaultyBackend be(2, VOCAB);
        const std::vector<int32_t> tok = {2, 3, 4};
        be.prefill(tok.data(), static_cast<int>(tok.size()), nullptr);
        be.use_slot(1);
        be.use_slot(0);
        EXPECT(be.slot_active(0) && be.slot_active(1) && be.slot() == 0);

        be.on_forward_err = [] { throw std::runtime_error("injected GPU hang"); };
        be.on_recover = [] { throw std::runtime_error("sticky recover err"); };

        Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
        IdleRecalibrator recal(immediate_recal_cfg());
        recal.set_log_stderr(false);
        recal.register_target(tona::server::make_pass_cost_recal_target(gen, 0.15, 100.0, [] { return 10.0; }));
        recal.request_recalibration("pass_cost");

        EXPECT(!recal.tick(0.0, true));
        EXPECT(!recal.tick(5.0, true));
        EXPECT(recal.stats().failures == 1);
        EXPECT(be.recover_calls.load() == 1);
        EXPECT(be.last_recover_slot.load() == 1);
        EXPECT(be.slot() == 0 && be.tokens() == tok);
    }

    // 2. use_slot() throws during probe pass -> recovers cleanly without terminating.
    {
        FaultyBackend be(2, VOCAB);
        be.use_slot(1);
        be.use_slot(0);
        int throws_left = 1;
        be.on_use_slot = [&](int s) {
            if (s == 0 && throws_left > 0) {
                --throws_left;
                throw std::runtime_error("injected use_slot err");
            }
        };

        Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
        IdleRecalibrator recal(immediate_recal_cfg());
        recal.set_log_stderr(false);
        recal.register_target(tona::server::make_pass_cost_recal_target(gen, 0.15, 100.0, [] { return 10.0; }));
        recal.request_recalibration("pass_cost");

        EXPECT(!recal.tick(0.0, true));
        EXPECT(!recal.tick(5.0, true));
        EXPECT(recal.stats().failures == 1);
        EXPECT(be.recover_calls.load() >= 1);
    }
}

void test_engine_idle_housekeeping_and_loop_survive_exceptions(Harness& h) {
    const EnvGuard g_recal("TONA_IDLE_RECAL", "1");
    const EnvGuard g_grace("TONA_IDLE_RECAL_GRACE_S", "0");
    FaultyBackend be(2, VOCAB);
    std::atomic<bool> vram_threw{false};
    std::atomic<bool> park_threw{false};
    std::atomic<bool> recal_threw{false};

    be.on_vram_tick = [&] {
        if (!vram_threw.exchange(true)) throw std::runtime_error("injected vram_tick err");
        return true;
    };
    be.on_take_park_request = [&] {
        if (vram_threw.load() && !park_threw.exchange(true)) throw std::runtime_error("injected park_req err");
        return false;
    };

    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    eng.set_pressure_test_hook([] { return tona::mem_pressure::Level::Normal; }, std::chrono::milliseconds(5), 5);
    if (auto* rec = eng.idle_recalibrator()) {
        rec->set_log_stderr(false);
        RecalTarget bad;
        bad.name = "throwing_target";
        bad.needs_recal = [](double, double, double) { return true; };
        bad.probe_step = [&](const std::function<bool()>&) -> RecalStepResult {
            if (!recal_threw.exchange(true)) throw std::runtime_error("injected recal target err");
            return {StepOutcome::Failed, 0.0, "done"};
        };
        bad.commit_staged = [] { return std::string{}; };
        bad.discard_staged = [] {};
        rec->register_target(std::move(bad));
        rec->request_recalibration("throwing_target");
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while ((!vram_threw.load() || !park_threw.load()) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT(vram_threw.load() && park_threw.load());

    auto j = make_job(make_prompt(8, 1), 4);
    eng.submit(j);
    EXPECT(!collect_job(*j).empty() && j->error.empty() && j->out_tokens == 4);
}

void test_interleaved_prefill_step_recovery(Harness& h) {
    const EnvGuard g_int("TONA_PREFILL_INTERLEAVE", "1");
    const EnvGuard g_sl("TONA_PREFILL_SLICE", "0");
    const EnvGuard g_ym("TONA_PREFILL_YIELD_MS", "20");

    // 1. abort_prefill(s, false) calls reset() only; abort_prefill(s, true) calls recover().
    {
        FaultyBackend be(2, VOCAB);
        be.chunk = 64;
        Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
        PrefillSession s1 = gen.begin_prefill(make_prompt(128, 1), {});
        const int r0 = be.recover_calls.load();
        const int rst0 = be.reset_calls.load();
        gen.abort_prefill(s1);
        EXPECT(be.recover_calls.load() == r0 && be.reset_calls.load() > rst0);

        PrefillSession s2 = gen.begin_prefill(make_prompt(128, 2), {});
        const int r1 = be.recover_calls.load();
        gen.abort_prefill(s2, true);
        EXPECT(be.recover_calls.load() == r1 + 1);
    }

    // 2. step_interleaved_prefill calls recover() on slice throw and survives recover() throwing.
    {
        FaultyBackend be(2, VOCAB);
        be.chunk = 64;
        std::atomic<double> clk{0.0};
        std::atomic<bool> wave_sent{false};
        std::atomic<bool> threw_slice{false};
        std::atomic<bool> threw_recover{false};

        Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
        gen.set_slice_clock([&] { return clk.load(); });
        gen.set_slice_budget(20);
        Engine eng(gen, *h.tok);

        auto gate = make_job(make_prompt(8, 10), 4);
        auto j1 = make_job(make_prompt(256, 1), 6);
        auto j2 = make_job(make_prompt(256, 2), 6);

        be.on_forward = [&](int slot, int64_t) {
            if (slot == 0 && !wave_sent.exchange(true)) {
                eng.submit(j1);
                eng.submit(j2);
            }
        };
        be.on_prefill = [&](int, int) {
            clk.store(clk.load() + 25.0);
            if (wave_sent.load() && !threw_slice.exchange(true)) throw std::runtime_error("injected slice failure");
        };
        be.on_recover = [&] {
            if (!threw_recover.exchange(true)) throw std::runtime_error("injected sticky recover failure");
        };

        eng.submit(gate);
        EXPECT(!collect_job(*gate).empty());
        EXPECT(!collect_job(*j1).empty() && j1->error.empty());
        EXPECT(!collect_job(*j2).empty() && j2->error.empty());
        EXPECT(threw_slice.load() && threw_recover.load());
        EXPECT(be.recover_calls.load() >= 1);
    }
}

void test_interleaved_prefill_admit_recovery(Harness& h) {
    const EnvGuard g_int("TONA_PREFILL_INTERLEAVE", "1");
    const EnvGuard g_sl("TONA_PREFILL_SLICE", "0");
    const EnvGuard g_ym("TONA_PREFILL_YIELD_MS", "20");

    // admit_interleaved_prefills calls recover() on backend failure and survives recover() throwing.
    FaultyBackend be(2, VOCAB);
    be.chunk = 64;
    std::atomic<double> clk{0.0};
    std::atomic<bool> wave_sent{false};
    std::atomic<bool> threw_admit{false};
    std::atomic<bool> threw_recover{false};

    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clk.load(); });
    gen.set_slice_budget(20);
    Engine eng(gen, *h.tok);

    auto gate = make_job(make_prompt(8, 20), 4);
    auto j1 = make_job(make_prompt(256, 3), 6);
    auto j2 = make_job(make_prompt(256, 4), 6);

    be.on_forward = [&](int slot, int64_t) {
        if (slot == 0 && !wave_sent.exchange(true)) {
            eng.submit(j1);
            eng.submit(j2);
        }
    };
    be.on_reset = [&] {
        if (wave_sent.load() && !threw_admit.exchange(true)) throw std::runtime_error("injected admit reset err");
    };
    be.on_recover = [&] {
        if (!threw_recover.exchange(true)) throw std::runtime_error("injected admit recover err");
    };
    be.on_prefill = [&](int, int) { clk.store(clk.load() + 25.0); };

    eng.submit(gate);
    EXPECT(!collect_job(*gate).empty());
    collect_job(*j1);
    collect_job(*j2);
    EXPECT(threw_admit.load() && threw_recover.load());
    EXPECT(be.recover_calls.load() >= 1);
    EXPECT(!j1->error.empty() || !j2->error.empty());

    auto follow = make_job(make_prompt(16, 5), 4);
    eng.submit(follow);
    EXPECT(!collect_job(*follow).empty() && follow->error.empty() && follow->out_tokens == 4);
}

// Contract: a failed pass recovers only the slot that failed. Another slot's sequence must decode on unchanged.
void test_recover_touches_only_failed_slot(Harness& h) {
    const auto prompt_a = make_prompt(8, 3);
    const auto prompt_b = make_prompt(8, 4);
    constexpr int kTokens = 24;

    std::string baseline;
    {
        FaultyBackend be(2, VOCAB);
        Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
        Engine eng(gen, *h.tok);
        auto j = make_job(prompt_a, kTokens);
        eng.submit(j);
        baseline = collect_job(*j);
        EXPECT(!baseline.empty() && j->error.empty());
    }

    FaultyBackend be(2, VOCAB);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto a = make_job(prompt_a, kTokens);
    auto b = make_job(prompt_b, 4);
    std::atomic<bool> b_sent{false};
    std::atomic<int> failed_slot{-1};
    be.on_forward = [&](int slot, int64_t pos) {
        if (slot == 0 && pos >= 12 && !b_sent.exchange(true)) eng.submit(b);
        // Only the second request can reach a slot other than 0 while A is decoding.
        if (slot != 0 && failed_slot.load() < 0) {
            failed_slot.store(slot);
            throw std::runtime_error("injected pass failure on a second slot");
        }
    };
    eng.submit(a);
    const std::string out_a = collect_job(*a);
    collect_job(*b);
    EXPECT(b_sent.load() && failed_slot.load() > 0);
    EXPECT(a->error.empty() && out_a == baseline);
    const std::lock_guard<std::mutex> lk(be.recover_mu);
    for (const int s : be.recover_slots) EXPECT(s == failed_slot.load());
}

}  // namespace

int main() {
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "0");
    return tona::test::run("engine_error_recovery", [] {
        Harness h;
        test_idle_recal_skips_inactive_cold_slots(h);
        test_idle_recal_survives_probe_and_use_slot_exceptions(h);
        test_engine_idle_housekeeping_and_loop_survive_exceptions(h);
        test_interleaved_prefill_step_recovery(h);
        test_interleaved_prefill_admit_recovery(h);
        test_recover_touches_only_failed_slot(h);
    });
}
