// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit and Generator integration tests for PassCostModel (#174): cold-start prior vs nullptr backend, online bounded
// RLS convergence across widths/slots/depths, outlier rejection, monotonicity, atomic per-(model, device, build) disk
// cache round-trip and invalidation, TONA_DETERMINISTIC freeze, and idle recalibration hooks (#181).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/backend.h"
#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_base.h"
#include "models/model_registry.h"
#include "server/generator.h"
#include "server/scheduler/pass_cost_model.h"
#include "server/warm_up.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

namespace {

using namespace tona;
using tona::server::PassCostCacheKey;
using tona::server::PassCostFit;
using tona::server::PassCostModel;
using tona::server::PassKind;
using tona::test::TempDir;

struct EnvGuard {
    std::string k, prev;
    bool had = false;
    EnvGuard(const char* name, const char* val) : k(name) {
        if (const char* old = std::getenv(name)) had = true, prev = old;
        tona::test::set_env(name, val);
    }
    ~EnvGuard() { had ? tona::test::set_env(k.c_str(), prev.c_str()) : tona::test::unset_env(k.c_str()); }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
};

bool is_near(double a, double b, double rel_tol) {
    const double scale = std::max(1.0, std::fabs(b));
    return std::fabs(a - b) <= rel_tol * scale;
}

double synth_ms(int w, int s, int64_t depth) {
    return 16.0 + 4.5 * static_cast<double>(w - 1) + 7.5 * static_cast<double>(s - 1) +
           0.35 * static_cast<double>(w) * (static_cast<double>(depth) / 1000.0);
}

void feed_grid(PassCostModel& m, int rounds) {
    const int widths[] = {1, 2, 4, 6, 8};
    const int slots[] = {1, 2, 3};
    const int64_t depths[] = {512, 4096, 16384, 32768, 65536};
    for (int r = 0; r < rounds; ++r) {
        for (const int s : slots) {
            for (const int64_t d : depths) {
                for (const int w : widths) {
                    const double jitter = (r % 2 == 0) ? 1.01 : 0.99;
                    EXPECT(m.observe_pass(w, s, d, synth_ms(w, s, d) * jitter));
                }
            }
        }
    }
}

void check_monotonic(const PassCostModel& m) {
    const int64_t depths[] = {0, 1024, 16384, 65536};
    for (int s = 1; s <= 4; ++s) {
        for (const int64_t d : depths) {
            for (int w = 1; w < backend::BMAX; ++w) {
                EXPECT(m.predict(w + 1, s, d) >= m.predict(w, s, d) - 1e-9);
                EXPECT(m.predict_multi(w + 1, s, d) >= m.predict_multi(w, s, d) - 1e-9);
                EXPECT(m.predict_dflash(w + 1, d) >= m.predict_dflash(w, d) - 1e-9);
            }
        }
    }
    for (int w = 1; w <= backend::BMAX; ++w) {
        EXPECT(m.predict(w, 2, 4096) >= m.predict(w, 1, 4096) - 1e-9);
        EXPECT(m.predict(w, 4, 4096) >= m.predict(w, 2, 4096) - 1e-9);
        EXPECT(m.predict(w, 1, 65536) >= m.predict(w, 1, 512) - 1e-9);
    }
}

void test_cold_start_with_and_without_prior() {
    backend::PassCosts prior;
    const double p_mtp[backend::BMAX + 1] = {0, 40.0, 50.0, 45.0, 62.0, 70.0, 78.0, 86.0, 94.0};
    const double p_mul[backend::BMAX + 1] = {0, 44.0, 58.0, 66.0, 74.0, 84.0, 92.0, 100.0, 108.0};
    const double p_dfl[backend::BMAX + 1] = {0, 38.0, 49.0, 57.0, 64.0, 72.0, 80.0, 88.0, 96.0};
    std::copy(p_mtp, p_mtp + backend::BMAX + 1, prior.pass);
    std::copy(p_mul, p_mul + backend::BMAX + 1, prior.multi);
    std::copy(p_dfl, p_dfl + backend::BMAX + 1, prior.dflash_pass);
    prior.step = 2.4;
    prior.fill = 3.1;
    prior.dflash_drf = 8.5;

    PassCostModel with_prior;
    with_prior.configure(&prior, false);
    EXPECT(with_prior.has_backend_prior());
    EXPECT(is_near(with_prior.predict_mtp(1, 0), 40.0, 1e-6));
    EXPECT(is_near(with_prior.predict_mtp(3, 0), 50.0, 1e-6));  // non-monotonic 45.0 clamped up to 50.0
    EXPECT(is_near(with_prior.predict_multi(4, 2, 0), 74.0, 1e-6));
    EXPECT(is_near(with_prior.predict_dflash(2, 0), 49.0, 1e-6));
    EXPECT(is_near(with_prior.mtp_step_ms(), 2.4, 1e-6));
    EXPECT(is_near(with_prior.mtp_fill_ms(), 3.1, 1e-6));
    EXPECT(is_near(with_prior.dflash_draft_ms(), 8.5, 1e-6));
    EXPECT(with_prior.fit().blend == 0.0);

    // First 3 samples keep blend == 0 when a backend prior exists (smooth ramp starts at sample 4).
    for (int i = 0; i < 3; ++i) EXPECT(with_prior.observe_pass(2, 1, 1024, 25.0));
    EXPECT(with_prior.fit().blend == 0.0);
    EXPECT(with_prior.observe_pass(2, 1, 1024, 25.0));
    EXPECT(with_prior.fit().blend > 0.0);

    // nullptr backend (new hardware): starts on fallback, self-calibrates from the very first sample.
    PassCostModel no_prior;
    no_prior.configure(nullptr, false);
    EXPECT(!no_prior.has_backend_prior());
    const double cold = no_prior.predict_mtp(1, 0);
    EXPECT(cold > 10.0);
    EXPECT(no_prior.observe_pass(1, 1, 0, 120.0));
    EXPECT(no_prior.fit().blend > 0.3);
    EXPECT(no_prior.predict_mtp(1, 0) > cold + 20.0);
}

void test_online_convergence_width_depth_slots() {
    PassCostModel no_prior;
    no_prior.configure(nullptr, false);
    feed_grid(no_prior, 3);
    check_monotonic(no_prior);
    const PassCostFit f0 = no_prior.fit();
    EXPECT(f0.samples == 225);
    EXPECT(f0.blend > 0.95);
    EXPECT(is_near(no_prior.predict(1, 1, 512), synth_ms(1, 1, 512), 0.12));
    EXPECT(is_near(no_prior.predict(4, 1, 16384), synth_ms(4, 1, 16384), 0.10));
    EXPECT(is_near(no_prior.predict(8, 3, 65536), synth_ms(8, 3, 65536), 0.10));
    EXPECT(is_near(f0.depth_ms, 0.35, 0.25));

    // Also converges cleanly when starting from a wrong backend prior.
    backend::PassCosts slow_prior;
    for (int w = 1; w <= backend::BMAX; ++w) {
        slow_prior.pass[w] = 80.0 + 15.0 * static_cast<double>(w - 1);
        slow_prior.multi[w] = 95.0 + 18.0 * static_cast<double>(w - 1);
    }
    PassCostModel with_prior;
    with_prior.configure(&slow_prior, false);
    feed_grid(with_prior, 4);
    check_monotonic(with_prior);
    EXPECT(is_near(with_prior.predict(4, 2, 16384), synth_ms(4, 2, 16384), 0.15));

    // Drafter EMA convergence and pin overrides.
    for (int i = 0; i < 30; ++i) {
        EXPECT(no_prior.observe_mtp_step(2.8));
        EXPECT(no_prior.observe_mtp_fill(3.5));
        EXPECT(no_prior.observe_dflash(9.2));
    }
    EXPECT(is_near(no_prior.mtp_step_ms(), 2.8, 0.05));
    EXPECT(is_near(no_prior.mtp_fill_ms(), 3.5, 0.05));
    EXPECT(is_near(no_prior.dflash_draft_ms(), 9.2, 0.05));

    no_prior.pin_mtp_step(1.9);
    no_prior.pin_mtp_fill(2.1);
    no_prior.pin_dflash_draft(7.4);
    EXPECT(!no_prior.observe_mtp_step(9.0));
    EXPECT(!no_prior.observe_mtp_fill(9.0));
    EXPECT(!no_prior.observe_dflash(25.0));
    EXPECT(is_near(no_prior.mtp_step_ms(), 1.9, 1e-6));
    EXPECT(is_near(no_prior.mtp_fill_ms(), 2.1, 1e-6));
    EXPECT(is_near(no_prior.dflash_draft_ms(), 7.4, 1e-6));
}

void test_outliers_and_invalid_samples() {
    PassCostModel m;
    m.configure(nullptr, false);
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    const double inf_v = std::numeric_limits<double>::infinity();
    EXPECT(!m.observe_pass(0, 1, 0, 20.0));
    EXPECT(!m.observe_pass(backend::BMAX + 1, 1, 0, 20.0));
    EXPECT(!m.observe_pass(1, 0, 0, 20.0));
    EXPECT(!m.observe_pass(1, 1, -1, 20.0));
    EXPECT(!m.observe_pass(1, 1, 0, nan_v));
    EXPECT(!m.observe_pass(1, 1, 0, inf_v));
    EXPECT(!m.observe_pass(1, 1, 0, -5.0));
    EXPECT(!m.observe_pass(1, 1, 0, 0.002));
    EXPECT(!m.observe_pass(1, 1, 0, 50000.0));
    EXPECT(m.fit().samples == 0);

    for (int i = 0; i < 20; ++i) {
        EXPECT(m.observe_pass(2, 1, 1024, 22.0));
        EXPECT(m.observe_mtp_step(1.5));
    }
    const double before = m.predict(2, 1, 1024);
    EXPECT(!m.observe_pass(2, 1, 1024, 400.0));  // desktop stall (> 4x)
    EXPECT(!m.observe_pass(2, 1, 1024, 1.0));    // impossible glitch (< 0.25x)
    EXPECT(!m.observe_mtp_step(40.0));           // drafter stall (> 4x)
    EXPECT(m.fit().outliers == 3);
    EXPECT(is_near(m.predict(2, 1, 1024), before, 1e-9));
}

void test_cache_round_trip_and_invalidation() {
    const TempDir dir("pass-cost-cache");
    const std::filesystem::path cdir = dir.path() / "cache";
    const PassCostCacheKey key{0x123456789abcdef0ull, "hip-gfx1200", "build-v1"};

    PassCostModel writer;
    writer.configure(nullptr, false);
    writer.bind_cache(key, cdir);
    feed_grid(writer, 2);
    EXPECT(writer.observe_mtp_step(2.2));
    EXPECT(writer.observe_mtp_fill(2.9));
    EXPECT(writer.observe_dflash(8.1));
    EXPECT(writer.save_cache());
    EXPECT(!writer.dirty());
    EXPECT(std::filesystem::exists(writer.cache_file_path()));

    PassCostModel reader;
    reader.configure(nullptr, false);
    reader.bind_cache(key, cdir);
    EXPECT(reader.load_cache());
    EXPECT(!reader.dirty());
    EXPECT(is_near(reader.predict(4, 2, 16384), writer.predict(4, 2, 16384), 1e-6));
    EXPECT(is_near(reader.mtp_step_ms(), writer.mtp_step_ms(), 1e-6));
    EXPECT(is_near(reader.mtp_fill_ms(), writer.mtp_fill_ms(), 1e-6));
    EXPECT(is_near(reader.dflash_draft_ms(), writer.dflash_draft_ms(), 1e-6));

    // Model, device, or build mismatch misses cleanly.
    for (const PassCostCacheKey& other : {
             PassCostCacheKey{0x9999999999999999ull, "hip-gfx1200", "build-v1"},
             PassCostCacheKey{0x123456789abcdef0ull, "cuda-sm89", "build-v1"},
             PassCostCacheKey{0x123456789abcdef0ull, "hip-gfx1200", "build-v2"},
         }) {
        PassCostModel miss;
        miss.configure(nullptr, false);
        miss.bind_cache(other, cdir);
        EXPECT(!miss.load_cache());
        EXPECT(miss.fit().samples == 0);
    }

    // Corrupt cache file and legacy v1 tag are rejected cleanly.
    {
        std::ofstream bad(writer.cache_file_path(), std::ios::trunc);
        bad << "tona-pass-cost-v2 123456789abcdef0 hip-gfx1200 build-v1\n-5.0 1.0 1.0 0.1 1.0 1.0 5.0 10\n";
    }
    PassCostModel bad_reader;
    bad_reader.configure(nullptr, false);
    bad_reader.bind_cache(key, cdir);
    EXPECT(!bad_reader.load_cache());
    {
        std::ofstream v1(writer.cache_file_path(), std::ios::trunc);
        v1 << "tona-pass-cost-v1 123456789abcdef0 hip-gfx1200 build-v1\n20.0 10.0 6.0 0.0 1.2 1.5 6.3 200\n";
    }
    EXPECT(!bad_reader.load_cache());

    // Env helpers: TONA_BUILD_ID, TONA_PASS_COST_CACHE_DIR, TONA_COSTS_CACHE=0.
    {
        const EnvGuard g_build("TONA_BUILD_ID", "test build 42");
        EXPECT(tona::server::default_pass_cost_build_id() == "test_build_42");
        const EnvGuard g_dir("TONA_PASS_COST_CACHE_DIR", cdir.string().c_str());
        EXPECT(tona::server::default_pass_cost_cache_dir() == cdir);
        const EnvGuard g_off("TONA_COSTS_CACHE", "0");
        EXPECT(tona::server::default_pass_cost_cache_dir().empty());
    }
}

void test_deterministic_freeze_and_recalibration_hooks() {
    const TempDir dir("pass-cost-det");
    const PassCostCacheKey key{0xabcdef0123456789ull, "metal-m3", "build-v1"};

    backend::PassCosts prior;
    for (int w = 1; w <= backend::BMAX; ++w) {
        prior.pass[w] = 30.0 + 6.0 * static_cast<double>(w - 1);
        prior.multi[w] = 35.0 + 7.0 * static_cast<double>(w - 1);
    }
    prior.step = 1.8;
    prior.fill = 2.2;
    prior.dflash_drf = 7.0;

    // Seed a cache file first in non-deterministic mode, then verify deterministic mode ignores it.
    PassCostModel seed;
    seed.configure(&prior, false);
    seed.bind_cache(key, dir.path());
    const PassCostFit cal{12.0, 3.0, 4.0, 0.25, 0.9, 1.1, 4.5, 200, 0, 0.0};
    EXPECT(seed.apply_calibration(cal, true));
    EXPECT(seed.fit().samples == 200);
    EXPECT(std::filesystem::exists(seed.cache_file_path()));

    PassCostModel det;
    det.configure(&prior, true);
    det.bind_cache(key, dir.path());
    EXPECT(det.deterministic());
    EXPECT(!det.load_cache());
    EXPECT(!det.observe_pass(4, 1, 8192, 10.0));
    EXPECT(!det.observe_mtp_step(0.5));
    EXPECT(!det.observe_mtp_fill(0.5));
    EXPECT(!det.observe_dflash(2.0));
    EXPECT(!det.apply_calibration(cal, false));
    EXPECT(!det.save_cache());
    EXPECT(is_near(det.predict_mtp(4, 8192), prior.pass[4], 1e-9));
    EXPECT(is_near(det.predict_multi(4, 2, 8192), prior.multi[4], 1e-9));
    EXPECT(is_near(det.mtp_step_ms(), 1.8, 1e-9));
    EXPECT(is_near(det.mtp_fill_ms(), 2.2, 1e-9));
    EXPECT(is_near(det.dflash_draft_ms(), 7.0, 1e-9));
    EXPECT(det.fit().samples == 0);

    // Idle recalibration hooks in non-deterministic mode.
    PassCostModel live;
    live.configure(&prior, false);
    EXPECT(!live.apply_calibration({-1.0, 1.0, 1.0, 0.1, 1.0, 1.0, 5.0, 50, 0, 0.0}, false));
    EXPECT(live.apply_calibration(cal, false));
    EXPECT(is_near(live.fit().base_ms, 12.0, 1e-6));
    live.reset_for_recalibration(true);
    EXPECT(live.fit().samples == 0);
    EXPECT(is_near(live.fit().base_ms, 12.0, 1e-6));  // warm start kept
    live.reset_for_recalibration(false);
    EXPECT(live.fit().base_ms > 25.0);  // reverted to prior
}

// Mock backend with nullptr pass_costs() and simulated clock latencies.
class TimedMtpBackend final : public backend::Backend {
public:
    TimedMtpBackend(uint32_t vocab, double& clock_ms) : vocab_(vocab), clock_ms_(clock_ms) {}

    int32_t next_tok(int slot, int64_t pos) const { return 3 + static_cast<int32_t>((int64_t{slot} * 2 + pos) % 7); }

    backend::Info info() const override { return {"timed-null-prior", 0, 0, 0, false, 0}; }
    const backend::Stats& stats() const override { return stats_; }
    const backend::PassCosts* pass_costs() const override { return nullptr; }
    const float* forward(const int32_t* tokens, int nb) override { return forward_multi(&slot_, &nb, 1, tokens); }
    const float* forward_multi(const int* slots, const int* n, int k, const int32_t* tok) override {
        int sum = 0;
        int64_t sum_pos = 0;
        for (int i = 0; i < k; ++i) sum += n[i], sum_pos += slots_[slots[i]].pos;
        clock_ms_ += synth_ms(std::clamp(sum, 1, backend::BMAX), k, k > 0 ? sum_pos / k : 0);
        logits_.assign(static_cast<size_t>(sum) * vocab_, 0.0f);
        int row = 0;
        for (int i = 0; i < k; ++i) {
            Slot& s = slots_[slots[i]];
            s.pass.assign(tok + row, tok + row + n[i]);
            for (int b = 0; b < n[i]; ++b) {
                const int32_t want = next_tok(slots[i], s.pos + b + 1);
                logits_[static_cast<size_t>(row + b) * vocab_ + static_cast<size_t>(want)] = 10.0f;
            }
            row += n[i];
        }
        return logits_.data();
    }
    void commit(int m) override {
        Slot& s = slots_[slot_];
        s.tokens.insert(s.tokens.end(), s.pass.begin(), s.pass.begin() + m);
        s.pos += m;
    }
    void prefill(const int32_t* tok, int n, std::vector<float>*) override {
        Slot& s = slots_[slot_];
        s.tokens.insert(s.tokens.end(), tok, tok + n);
        s.pos += n;
    }
    void reset() override { slots_[slot_] = {}; }
    int64_t pos() const override { return slots_[slot_].pos; }
    int64_t max_ctx() const override { return 4096; }
    const std::vector<int32_t>& tokens() const override { return slots_[slot_].tokens; }
    int seqs() const override { return 2; }
    int slot() const override { return slot_; }
    void use_slot(int s) override { slot_ = s; }
    bool has_mtp() const override { return true; }
    backend::MtpPick mtp_fill(int32_t token) override {
        if (token >= 0) clock_ms_ += 2.6;
        slots_[slot_].mtp_step = 0;
        return {next_tok(slot_, slots_[slot_].pos + 1), 0.95};
    }
    backend::MtpPick mtp_step(int32_t) override {
        clock_ms_ += 1.9;
        const int step = ++slots_[slot_].mtp_step;
        return {next_tok(slot_, slots_[slot_].pos + step + 1), 0.95};
    }

private:
    struct Slot {
        std::vector<int32_t> tokens, pass;
        int64_t pos = 0;
        int mtp_step = 0;
    };
    uint32_t vocab_;
    double& clock_ms_;
    Slot slots_[2];
    int slot_ = 0;
    std::vector<float> logits_;
    backend::Stats stats_;
};

void test_generator_online_fit_and_cache_restart() {
    const TempDir dir("pass-cost-gen");
    const std::string model_path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    const auto model = tona::load_model(model_path);
    const Tokenizer tok(model->gguf());
    const server::ChatFormat& chat = server::chat_format(model->chat_family());
    const std::filesystem::path cache_dir = dir.path() / "pass-cache";

    const EnvGuard g_dir("TONA_PASS_COST_CACHE_DIR", cache_dir.string().c_str());
    const EnvGuard g_build("TONA_BUILD_ID", "gen-test-v1");
    double clock_ms = 100.0;
    TimedMtpBackend be(model->dims().vocab, clock_ms);

    double learned_pred = 0.0;
    {
        server::Generator gen(*model, be, nullptr, tok, chat);
        gen.set_slice_clock([&] { return clock_ms; });
        EXPECT(!gen.pass_cost_model().has_backend_prior());

        const std::vector<int32_t> p0 = {3, 4, 5, 6, 7, 8, 9, 3};
        be.use_slot(0);
        gen.prefill(p0);
        auto s0 = gen.begin(80, [](int32_t) { return true; });
        for (int step = 0; step < 8 && !s0->done; ++step) gen.advance({s0.get()});

        be.use_slot(1);
        gen.prefill(p0);
        auto s1 = gen.begin(80, [](int32_t) { return true; });
        while (!s0->done || !s1->done) {
            std::vector<server::Stream*> live;
            if (!s0->done) live.push_back(s0.get());
            if (!s1->done) live.push_back(s1.get());
            gen.advance(live);
        }

        const PassCostFit f = gen.pass_cost_model().fit();
        EXPECT(f.samples >= 6);
        EXPECT(f.blend > 0.7);
        EXPECT(is_near(f.mtp_fill_ms, 2.6, 0.15));
        EXPECT(is_near(f.mtp_step_ms, 1.9, 0.15));
        learned_pred = gen.pass_cost_model().predict(4, 2, 1024);
        EXPECT(learned_pred > 25.0 && learned_pred < 60.0);
    }  // ~Generator flushes dirty pass-cost cache to disk

    // Second Generator loads the persisted calibration immediately at startup.
    server::Generator gen2(*model, be, nullptr, tok, chat);
    EXPECT(gen2.pass_cost_model().fit().samples >= 6);
    EXPECT(is_near(gen2.pass_cost_model().predict(4, 2, 1024), learned_pred, 1e-6));

    // Verify Generator recalibration hook wrappers (#181).
    gen2.reset_pass_costs_for_recalibration(true);
    EXPECT(gen2.pass_cost_model().fit().samples == 0);
    const PassCostFit cal{14.0, 3.5, 5.0, 0.2, 1.4, 2.0, 5.5, 100, 0, 0.0};
    EXPECT(gen2.apply_pass_cost_calibration(cal, true));
    EXPECT(is_near(gen2.pass_cost_model().fit().base_ms, 14.0, 1e-6));
}

void test_warm_up_does_not_poison_pass_cost() {
    const TempDir dir("pass-cost-warmup");
    const auto model = load_model(tona::test::lc::write_tiny_bolt(dir, "tiny.gguf"));
    std::vector<std::string> toks;
    std::vector<int32_t> types;
    for (uint32_t i = 0; i < model->dims().vocab; ++i) {
        toks.push_back(i == 11 ? "<eos>" : std::string(1, static_cast<char>('a' + i)));
        types.push_back(i == 11 ? 3 : 1);
    }
    tona::test::GgufWriter w;
    w.header(0, 7);
    w.kv_str("tokenizer.ggml.model", "gpt2"), w.kv_str("tokenizer.ggml.pre", "qwen35");
    w.kv_arr_str("tokenizer.ggml.tokens", toks), w.kv_arr_i32("tokenizer.ggml.token_type", types);
    w.kv_arr_str("tokenizer.ggml.merges", {}), w.kv_u32("tokenizer.ggml.eos_token_id", 11);
    w.kv_str("general.architecture", "test");
    const auto tok_path = dir.path() / "tok.gguf";
    w.save(tok_path);
    const Gguf tok_file(tok_path.string());
    const Tokenizer tok(tok_file);
    const server::ChatFormat& chat = server::chat_format(model->chat_family());
    const EnvGuard g_off("TONA_COSTS_CACHE", "0");
    double clock_ms = 100.0;
    TimedMtpBackend be(model->dims().vocab, clock_ms);
    server::Generator gen(*model, be, nullptr, tok, chat);
    gen.set_slice_clock([&] { return clock_ms; });
    const PassCostFit before = gen.pass_cost_model().fit();
    EXPECT(server::warm_up(gen, tok, "hip-gfx1200") > 0.0);
    const PassCostFit after = gen.pass_cost_model().fit();
    EXPECT(after.samples == 0 && !gen.pass_cost_model().dirty());
    EXPECT(is_near(after.width_ms, before.width_ms, 1e-9) && is_near(after.mtp_fill_ms, before.mtp_fill_ms, 1e-9));
    EXPECT(gen.pass_cost_model().observing());
}

}  // namespace

int main() {
    test_cold_start_with_and_without_prior();
    test_online_convergence_width_depth_slots();
    test_outliers_and_invalid_samples();
    test_cache_round_trip_and_invalidation();
    test_deterministic_freeze_and_recalibration_hooks();
    test_generator_online_fit_and_cache_restart();
    test_warm_up_does_not_poison_pass_cost();
    return tona::test::finish("test_pass_cost_model");
}
