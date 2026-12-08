// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit and integration tests for Issue #181: idle recalibration of schedule-only parameters (grace timer, drift
// trigger, immediate abort on request or desktop activity, multi-round hysteresis, TONA_DETERMINISTIC=1 freeze,
// atomic commit + per-(model, device, build) disk cache persistence, and PassCostModel / Engine integration).
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "core/backend.h"
#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/generator.h"
#include "server/http_util.h"
#include "server/scheduler/idle_recal.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

namespace {

using namespace tona;
using tona::server::Engine;
using tona::server::Generator;
using tona::server::IdleRecalConfig;
using tona::server::IdleRecalibrator;
using tona::server::Job;
using tona::server::PassCostFit;
using tona::server::RecalStepResult;
using tona::server::RecalTarget;
using tona::server::StepOutcome;
using tona::test::TempDir;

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

bool is_close(double a, double b, double rel_tol) { return std::fabs(a - b) <= rel_tol * std::max(1.0, std::fabs(b)); }

IdleRecalConfig fast_cfg() {
    IdleRecalConfig cfg;
    cfg.idle_grace_s = 10.0;
    cfg.recal_interval_s = 100.0;
    cfg.cooldown_s = 5.0;
    cfg.hysteresis_margin = 0.08;
    cfg.consecutive_rounds = 2;
    cfg.max_probe_ms = 100.0;
    cfg.enabled = true;
    cfg.deterministic = false;
    return cfg;
}

void test_idle_grace_and_drift_trigger() {
    IdleRecalConfig cfg = fast_cfg();
    cfg.consecutive_rounds = 1;
    IdleRecalibrator recal(cfg);
    recal.set_log_stderr(false);

    bool drifted = false;
    int probe_calls = 0;
    int commits = 0;
    RecalTarget t;
    t.name = "sched_knob";
    t.needs_recal = [&](double now_s, double last_s, double interval_s) {
        return drifted || (last_s >= 0.0 ? now_s - last_s >= interval_s : now_s >= interval_s);
    };
    t.probe_step = [&](const std::function<bool()>&) -> RecalStepResult {
        ++probe_calls;
        return {StepOutcome::Ready, 0.25, ""};
    };
    t.commit_staged = [&] {
        ++commits;
        drifted = false;
        return std::string("knob 1.0->1.25");
    };
    t.discard_staged = [] {};
    recal.register_target(std::move(t));

    // Inside grace period (< 10 s): no probe even with drift set.
    drifted = true;
    EXPECT(!recal.tick(5.0, true));
    EXPECT(!recal.tick(14.0, true));
    EXPECT(probe_calls == 0);

    // Busy resets idle grace window.
    recal.on_busy(14.5);
    EXPECT(!recal.tick(15.0, true));
    EXPECT(!recal.tick(24.0, true));
    EXPECT(probe_calls == 0);

    // After 10 s continuous idle (t=25.0): drift triggers probe and commits.
    EXPECT(!recal.tick(25.0, true));
    EXPECT(probe_calls == 1 && commits == 1);
    EXPECT(recal.stats().starts == 1 && recal.stats().commits == 1);

    // Explicit recalibration request triggers on next idle tick once grace is satisfied.
    recal.request_recalibration("sched_knob");
    EXPECT(!recal.tick(26.0, true));
    EXPECT(probe_calls == 2 && commits == 2);
}

void test_immediate_abort_request_and_desktop() {
    IdleRecalConfig cfg = fast_cfg();
    cfg.consecutive_rounds = 1;
    IdleRecalibrator recal(cfg);
    recal.set_log_stderr(false);

    bool desk_busy = false;
    recal.set_desktop_busy_fn([&] { return desk_busy; });

    int step_n = 0;
    int discards = 0;
    int commits = 0;
    bool fail_next = false;
    RecalTarget t;
    t.name = "multi_step";
    t.needs_recal = [](double, double, double) { return true; };
    t.probe_step = [&](const std::function<bool()>& abort_fn) -> RecalStepResult {
        if (abort_fn()) return {StepOutcome::Aborted, 0.0, "abort"};
        if (fail_next) return {StepOutcome::Failed, 0.0, "probe timeout"};
        if (++step_n < 3) return {StepOutcome::More, 0.0, ""};
        step_n = 0;
        return {StepOutcome::Ready, 0.30, ""};
    };
    t.commit_staged = [&] {
        ++commits;
        return std::string("committed");
    };
    t.discard_staged = [&] {
        ++discards;
        step_n = 0;
    };
    recal.register_target(std::move(t));

    // Enter idle, pass grace, start step 1 of 3.
    EXPECT(!recal.tick(0.0, true));
    EXPECT(recal.tick(10.0, true));
    EXPECT(recal.probing());

    // Incoming request aborts immediately without committing.
    recal.notify_request_arrival();
    EXPECT(!recal.tick(10.5, true));
    EXPECT(!recal.probing());
    EXPECT(commits == 0 && discards == 1 && recal.stats().aborts_request == 1);
    recal.on_busy(11.0);

    // Re-enter idle, start probe, then desktop activity spikes -> immediate abort.
    EXPECT(!recal.tick(20.0, true));
    EXPECT(recal.tick(30.0, true));
    EXPECT(recal.probing());
    desk_busy = true;
    EXPECT(!recal.tick(30.5, true));
    EXPECT(!recal.probing());
    EXPECT(commits == 0 && discards == 2 && recal.stats().aborts_desktop == 1);

    // Desktop calms down, probe returns Failed -> discarded + cooldown + failure counted.
    desk_busy = false;
    fail_next = true;
    EXPECT(!recal.tick(40.0, true));
    EXPECT(!recal.tick(50.0, true));
    EXPECT(commits == 0 && recal.stats().failures == 1);
}

void test_hysteresis_and_multi_round_confirm() {
    IdleRecalConfig cfg = fast_cfg();
    cfg.consecutive_rounds = 2;
    cfg.hysteresis_margin = 0.08;
    IdleRecalibrator recal(cfg);
    recal.set_log_stderr(false);

    double next_delta = 0.04;
    int commits = 0;
    RecalTarget t;
    t.name = "hyst";
    t.needs_recal = [](double, double, double) { return true; };
    t.probe_step = [&](const std::function<bool()>&) -> RecalStepResult {
        return {StepOutcome::Ready, next_delta, ""};
    };
    t.commit_staged = [&] {
        ++commits;
        return std::string("applied");
    };
    t.discard_staged = [] {};
    recal.register_target(std::move(t));

    EXPECT(!recal.tick(0.0, true));

    // 4% delta < 8% hysteresis -> skipped.
    next_delta = 0.04;
    EXPECT(!recal.tick(10.0, true));
    EXPECT(commits == 0 && recal.stats().skipped_hysteresis == 1);

    // 20% delta -> round 1 of 2 (confirm pending, no commit yet).
    next_delta = 0.20;
    EXPECT(!recal.tick(20.0, true));
    EXPECT(commits == 0 && recal.stats().pending_confirms == 1);

    // Transient drop to 3% resets consecutive counter.
    next_delta = 0.03;
    EXPECT(!recal.tick(30.0, true));
    EXPECT(commits == 0 && recal.stats().skipped_hysteresis == 2);

    // Two consecutive rounds at 22% -> confirms then commits atomically.
    next_delta = 0.22;
    EXPECT(!recal.tick(40.0, true));
    EXPECT(commits == 0 && recal.stats().pending_confirms == 2);
    EXPECT(!recal.tick(50.0, true));
    EXPECT(commits == 1 && recal.stats().commits == 1);

    const auto evs = recal.recent_events();
    EXPECT(!evs.empty() && evs.back().action == "commit" && evs.back().target == "hyst");
}

void test_deterministic_freeze_and_env_config() {
    {
        const EnvGuard g1("TONA_IDLE_RECAL", "1");
        const EnvGuard g2("TONA_IDLE_RECAL_GRACE_S", "12");
        const EnvGuard g3("TONA_IDLE_RECAL_INTERVAL_S", "600");
        const EnvGuard g4("TONA_IDLE_RECAL_COOLDOWN_S", "15");
        const EnvGuard g5("TONA_IDLE_RECAL_HYSTERESIS", "0.12");
        const EnvGuard g6("TONA_IDLE_RECAL_ROUNDS", "3");
        const IdleRecalConfig live_cfg = IdleRecalConfig::from_env(false);
        EXPECT(live_cfg.enabled && !live_cfg.deterministic);
        EXPECT(is_close(live_cfg.idle_grace_s, 12.0, 1e-6));
        EXPECT(is_close(live_cfg.recal_interval_s, 600.0, 1e-6));
        EXPECT(is_close(live_cfg.cooldown_s, 15.0, 1e-6));
        EXPECT(is_close(live_cfg.hysteresis_margin, 0.12, 1e-6));
        EXPECT(live_cfg.consecutive_rounds == 3);

        const IdleRecalConfig det_cfg = IdleRecalConfig::from_env(true);
        EXPECT(!det_cfg.enabled && det_cfg.deterministic);
    }

    IdleRecalConfig det = fast_cfg();
    det.deterministic = true;
    IdleRecalibrator recal(det);
    recal.set_log_stderr(false);
    int probe_calls = 0;
    RecalTarget t;
    t.name = "frozen";
    t.needs_recal = [](double, double, double) { return true; };
    t.probe_step = [&](const std::function<bool()>&) -> RecalStepResult {
        ++probe_calls;
        return {StepOutcome::Ready, 0.5, ""};
    };
    t.commit_staged = [] { return std::string("never"); };
    t.discard_staged = [] {};
    recal.register_target(std::move(t));

    recal.request_recalibration();
    EXPECT(!recal.enabled() && recal.deterministic());
    EXPECT(!recal.tick(0.0, true));
    EXPECT(!recal.tick(500.0, true));
    EXPECT(probe_calls == 0 && recal.stats().commits == 0 && recal.recent_events().empty());
}

class RecalMockBackend final : public backend::Backend {
public:
    RecalMockBackend(uint32_t vocab, double& clock_ms) : vocab_(vocab), clock_ms_(clock_ms) {
        for (int w = 1; w <= backend::BMAX; ++w) {
            prior_.pass[w] = 50.0 + 10.0 * static_cast<double>(w - 1);
            prior_.multi[w] = 55.0 + 11.0 * static_cast<double>(w - 1);
        }
        prior_.step = 1.5;
        prior_.fill = 2.0;
    }

    double true_base_ms = 18.0;
    double true_width_ms = 4.0;
    size_t reserve_bytes = 1024ULL << 20;
    size_t headroom_bytes = 2048ULL << 20;
    int forward_calls = 0;

    backend::Info info() const override { return {"recal-mock-gpu", 0, 0, 0, false, 0}; }
    const backend::Stats& stats() const override { return stats_; }
    const backend::PassCosts* pass_costs() const override { return &prior_; }
    backend::KvPoolStats kv_pool_stats() const override {
        backend::KvPoolStats st;
        st.slots_total = 2;
        st.slots_active = 2;
        st.vram_reserve_floor_bytes = 1024ULL << 20;
        st.vram_effective_reserve_bytes = reserve_bytes;
        st.headroom_bytes = headroom_bytes;
        return st;
    }
    const float* forward(const int32_t* tok, int nb) override {
        ++forward_calls;
        clock_ms_ += true_base_ms + true_width_ms * static_cast<double>(std::max(1, nb) - 1);
        logits_.assign(static_cast<size_t>(nb) * vocab_, 0.0f);
        for (int i = 0; i < nb; ++i) logits_[static_cast<size_t>(i) * vocab_ + 3] = 10.0f;
        slots_[slot_].pending.assign(tok, tok + nb);
        return logits_.data();
    }
    const float* forward_multi(const int*, const int* n, int k, const int32_t* tok) override {
        int sum = 0;
        for (int i = 0; i < k; ++i) sum += n[i];
        return forward(tok, sum);
    }
    void commit(int m) override {
        Slot& s = slots_[slot_];
        s.tokens.insert(s.tokens.end(), s.pending.begin(), s.pending.begin() + m);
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

private:
    struct Slot {
        std::vector<int32_t> tokens, pending;
        int64_t pos = 0;
    };
    uint32_t vocab_;
    double& clock_ms_;
    backend::PassCosts prior_;
    Slot slots_[2];
    int slot_ = 0;
    std::vector<float> logits_;
    backend::Stats stats_;
};

void test_pass_cost_end_to_end_recalibration_and_cache() {
    const TempDir dir("idle-recal-e2e");
    const std::string model_path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    const auto model = tona::load_model(model_path);
    const Tokenizer tok(model->gguf());
    const server::ChatFormat& chat = server::chat_format(model->chat_family());
    const std::filesystem::path cache_dir = dir.path() / "pass-cache";

    const EnvGuard g_dir("TONA_PASS_COST_CACHE_DIR", cache_dir.string().c_str());
    const EnvGuard g_build("TONA_BUILD_ID", "idle-recal-test-v1");
    double clock_ms = 0.0;
    RecalMockBackend be(model->dims().vocab, clock_ms);

    // Desktop activity probe detects VRAM reserve expansion and headroom pressure.
    const auto desk_probe = tona::server::make_desktop_busy_probe(be);
    EXPECT(!desk_probe());
    be.reserve_bytes = 1536ULL << 20;
    EXPECT(desk_probe());
    be.reserve_bytes = 1024ULL << 20;
    be.headroom_bytes = 512ULL << 20;
    EXPECT(desk_probe());
    be.headroom_bytes = 2048ULL << 20;
    EXPECT(!desk_probe());

    {
        Generator gen(*model, be, nullptr, tok, chat);
        EXPECT(is_close(gen.pass_cost_model().predict_mtp(1, 0), 50.0, 1e-6));

        IdleRecalConfig cfg = fast_cfg();
        cfg.consecutive_rounds = 2;
        IdleRecalibrator recal(cfg);
        recal.set_log_stderr(false);
        recal.set_desktop_busy_fn(desk_probe);
        recal.register_target(tona::server::make_pass_cost_recal_target(gen, cfg.drift_threshold, cfg.max_probe_ms,
                                                                        [&] { return clock_ms; }));
        recal.request_recalibration("pass_cost");

        // Round 1 (9 single-pass steps): confirms drift without switching yet.
        EXPECT(!recal.tick(0.0, true));
        for (int i = 0; i < 8; ++i) EXPECT(recal.tick(10.0 + i * 0.1, true));
        EXPECT(!recal.tick(11.0, true));
        EXPECT(recal.stats().pending_confirms == 1 && recal.stats().commits == 0);
        EXPECT(is_close(gen.pass_cost_model().predict_mtp(1, 0), 50.0, 1e-6));

        // Round 2 (after cooldown): confirms 2/2, commits atomically, persists cache.
        for (int i = 0; i < 8; ++i) EXPECT(recal.tick(20.0 + i * 0.1, true));
        EXPECT(!recal.tick(21.0, true));
        EXPECT(recal.stats().commits == 1);
        const PassCostFit fitted = gen.pass_cost_model().fit();
        EXPECT(is_close(fitted.base_ms, 18.0, 0.05));
        EXPECT(is_close(fitted.width_ms, 4.0, 0.05));
        EXPECT(std::filesystem::exists(gen.pass_cost_model().cache_file_path()));
        const auto evs = recal.recent_events();
        EXPECT(!evs.empty() && evs.back().action == "commit" && evs.back().detail.contains("idle-recal-test-v1"));
    }

    // Fresh Generator reloads the persisted recalibration immediately from disk.
    Generator gen2(*model, be, nullptr, tok, chat);
    EXPECT(is_close(gen2.pass_cost_model().fit().base_ms, 18.0, 0.05));
    EXPECT(is_close(gen2.pass_cost_model().fit().width_ms, 4.0, 0.05));

    // Engine smoke test with IdleRecalibrator wired: serving a request completes cleanly.
    const EnvGuard g_recal("TONA_IDLE_RECAL", "1");
    Engine eng(gen2, tok);
    EXPECT(eng.idle_recalibrator() != nullptr && eng.idle_recalibrator()->enabled());
    auto j = std::make_shared<Job>();
    j->prompt = {3, 4, 5, 6};
    j->max_tokens = 4;
    j->smp.temperature = 0;
    eng.submit(j);
    std::string out;
    tona::server::drain(*j, [&](const std::string& s) { return out += s, true; }, [] { return true; });
    EXPECT(j->error.empty() && j->out_tokens == 4);
}

}  // namespace

int main() {
    test_idle_grace_and_drift_trigger();
    test_immediate_abort_request_and_desktop();
    test_hysteresis_and_multi_round_confirm();
    test_deterministic_freeze_and_env_config();
    test_pass_cost_end_to_end_recalibration_and_cache();
    return tona::test::finish("test_idle_recal");
}
