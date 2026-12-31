// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deterministic CPU unit tests for server/context/context_hook.h (#74): mode parsing, cooperative cancellation on
// foreground turns and hot-swap/unload, never waking an unloaded ModelLifecycle (#311/#522), and request rewriting.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <thread>

#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/context/context_hook.h"
#include "server/request_options.h"
#include "server/schema/json_schema.h"
#include "server/server_context.h"
#include "server/tests/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

namespace {

using namespace tona::server;

void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr)

void set_env_var(const char* key, const char* val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

struct EnvGuard {
    std::string key;
    std::string old_val;
    bool had_old = false;
    EnvGuard(std::string k, const char* val) : key(std::move(k)) {
        if (const char* cur = std::getenv(key.c_str())) {
            had_old = true;
            old_val = cur;
        }
        set_env_var(key.c_str(), val);
    }
    ~EnvGuard() { set_env_var(key.c_str(), had_old ? old_val.c_str() : nullptr); }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
};

void test_mode_parsing() {
    CHECK(parse_lookback_mode(nullptr) == LookbackMode::Auto);
    CHECK(parse_lookback_mode("") == LookbackMode::Auto);
    CHECK(parse_lookback_mode("0") == LookbackMode::Off);
    CHECK(parse_lookback_mode("off") == LookbackMode::Off);
    CHECK(parse_lookback_mode("auto") == LookbackMode::Auto);
    CHECK(parse_lookback_mode("AUTO") == LookbackMode::Auto);
    CHECK(parse_lookback_mode("1") == LookbackMode::On);
    CHECK(parse_lookback_mode("on") == LookbackMode::On);
    CHECK(std::string(lookback_mode_name(LookbackMode::Off)) == "off");
    CHECK(std::string(lookback_mode_name(LookbackMode::Auto)) == "auto");
    CHECK(std::string(lookback_mode_name(LookbackMode::On)) == "on");

    // Production default: Auto + persist + mask_tools when TONA_DETERMINISTIC is unset.
    {
        const EnvGuard g_det("TONA_DETERMINISTIC", nullptr);
        const EnvGuard g_lb("TONA_LOOKBACK", nullptr);
        const EnvGuard g_per("TONA_LOOKBACK_PERSIST", nullptr);
        const EnvGuard g_msk("TONA_LOOKBACK_MASK_TOOLS", nullptr);
        const auto s = ContextSettings::from_env(16384);
        CHECK(s.params.n_ctx == 16384);
        CHECK(s.mode == LookbackMode::Auto);
        CHECK(s.enabled());
        CHECK(s.persist);
        CHECK(s.params.mask_tools);
    }

    // Golden safety guard: TONA_DETERMINISTIC=1 keeps unset TONA_LOOKBACK inactive and persist off.
    {
        const EnvGuard g_det("TONA_DETERMINISTIC", "1");
        const EnvGuard g_lb("TONA_LOOKBACK", nullptr);
        const EnvGuard g_per("TONA_LOOKBACK_PERSIST", nullptr);
        const auto s = ContextSettings::from_env(16384);
        CHECK(s.mode == LookbackMode::Off);
        CHECK(!s.enabled());
        CHECK(!s.persist);
    }

    // Explicit TONA_LOOKBACK=on overrides the deterministic guard.
    {
        const EnvGuard g_det("TONA_DETERMINISTIC", "1");
        const EnvGuard g_lb("TONA_LOOKBACK", "on");
        const EnvGuard g_per("TONA_LOOKBACK_PERSIST", "1");
        const EnvGuard g_msk("TONA_LOOKBACK_MASK_TOOLS", "0");
        const auto s = ContextSettings::from_env(16384);
        CHECK(s.mode == LookbackMode::On);
        CHECK(s.enabled());
        CHECK(s.persist);
        CHECK(!s.params.mask_tools);
    }
}

void test_never_wakes_unloaded_model() {
    ServerContext ctx;
    std::atomic<int> loads{0};
    LifecycleConfig lcfg;
    lcfg.lazy_load = true;
    ctx.active()->lifecycle = std::make_unique<ModelLifecycle>(lcfg, [&] { loads++; }, [] {});

    ContextSettings set;
    set.mode = LookbackMode::Auto;
    set.idle_s = 0.0;
    set.persist = false;
    set.params.n_ctx = 4096;
    ContextHook hook(ctx, set);

    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    CHECK(loads.load() == 0);
    CHECK(!hook.can_run_background(*ctx.active()));
    CHECK(ctx.active()->lifecycle->state() == ModelState::Unloaded);
}

void test_yields_on_foreground_and_cancel() {
    ServerContext ctx;
    ContextSettings set;
    set.mode = LookbackMode::On;
    set.idle_s = 0.0;
    set.summaries = false;
    set.persist = false;
    set.params.n_ctx = 4096;
    ContextHook hook(ctx, set);

    auto bg_job = std::make_shared<Job>();
    bg_job->idle = true;
    hook.track_bg_job(bg_job);
    CHECK(!bg_job->cancel.load());

    {
        auto fg = hook.enter_foreground();
        auto moved = std::move(fg);
        CHECK(bg_job->cancel.load());
        CHECK(hook.foreground_idle_ms() == -1);
    }
    CHECK(hook.foreground_idle_ms() >= 0);

    auto bg_job2 = std::make_shared<Job>();
    bg_job2->idle = true;
    hook.track_bg_job(bg_job2);
    hook.cancel_background();
    CHECK(bg_job2->cancel.load());
    hook.clear_bg_job();
}

void test_yields_when_unload_pending() {
    ServerContext ctx;
    LifecycleConfig lcfg;
    lcfg.lazy_load = false;
    ctx.active()->lifecycle = std::make_unique<ModelLifecycle>(lcfg, [] {}, [] {});
    CHECK(ctx.active()->lifecycle->load_now().empty());

    ContextSettings set;
    set.mode = LookbackMode::On;
    set.idle_s = 0.0;
    set.persist = false;
    set.params.n_ctx = 4096;
    ContextHook hook(ctx, set);

    auto res = ctx.active()->lifecycle->acquire_lease();
    CHECK(static_cast<bool>(res));
    CHECK(!ctx.active()->lifecycle->request_unload());
    CHECK(ctx.active()->lifecycle->snapshot().unload_pending);
    CHECK(!hook.can_run_background(*ctx.active()));
    res.lease.release();
}

void test_rewrite_and_status() {
    ServerContext ctx;
    ContextSettings set;
    set.mode = LookbackMode::On;
    set.summaries = false;
    set.persist = false;
    set.params.n_ctx = 2000;
    set.params.trigger = 0.50;
    set.params.summary_frac = 0.30;
    set.params.tail_frac = 0.25;
    ContextHook hook(ctx, set);

    Request q;
    q.msgs.push_back({"system", "System prompt.", "", {}});
    q.msgs.push_back({"user", "Build ledgerd. Never edit vendor/ files.", "", {}});
    q.msgs.push_back({"assistant", "Decision: use rates_old.csv.", "", {}});
    const std::string pad(1200, 'z');
    for (int i = 0; i < 6; i++) {
        q.msgs.push_back({"user", "Step " + std::to_string(i), "", {}});
        q.msgs.push_back({"assistant", "Output " + pad, "", {}});
    }
    q.msgs.push_back({"user", "Switch rates now.", "", {}});
    q.msgs.push_back({"assistant", "Reversal: use rates_new.json, not from rates_old.csv any more.", "", {}});

    hook.rewrite(*ctx.active(), q);
    const json st = hook.status();
    CHECK(st["mode"] == "on");
    CHECK(st["enabled"] == true);
    CHECK(st["compactions"].get<int64_t>() == 1);
    CHECK(st["requests_rewritten"].get<int64_t>() == 1);

    CHECK(q.msgs.size() >= 2);
    const std::string& compacted_head = q.msgs[1].content;
    CHECK(compacted_head.contains("vendor/"));
    CHECK(compacted_head.contains("rates_new.json"));
    CHECK(!compacted_head.contains("rates_old.csv"));
}

void test_idle_request_json_schema() {
    const std::vector<Message> msgs = {{"system", "Emit JSON diff.", "", {}}, {"user", "Section text.", "", {}}};
    const Request q = ContextHook::make_idle_request(msgs, 1024);
    CHECK(!q.thinking);
    CHECK(q.max_tokens == 1024);
    CHECK(q.temperature == 0.0f);
    CHECK(q.response_format == ResponseFormatKind::json_schema);
    CHECK(q.response_schema_name == "ledger_diff");
    CHECK(q.response_schema_strict);
    CHECK(q.response_schema != nullptr);

    Job job;
    configure_job(job, q);
    CHECK(job.smp.schema == q.response_schema);

    schema::JsonSchemaConstrainer ok(q.response_schema);
    CHECK(ok.advance(
        R"({"add":[{"kind":"decision","text":"Use rates_new.json"}],"resolve":[],"section_summary":"Switched rates.","supersede":[]})"));
    CHECK(ok.is_complete());

    const schema::JsonSchemaConstrainer bad(q.response_schema);
    CHECK(!bad.can_accept("I will keep T1 open."));
    CHECK(!bad.can_accept(R"({"unexpected":true})"));
}

void test_effort_switch_and_deterministic_reserve() {
    ServerContext ctx;
    ContextSettings set;
    set.mode = LookbackMode::On;
    set.summaries = false;
    set.persist = false;
    set.params.n_ctx = 4000;
    set.params.trigger = 0.75;
    set.params.mask_tools = false;
    set.step_tokens = 400;

    Request base;
    base.msgs.push_back({"system", "System prompt.", "", {}});
    base.msgs.push_back({"user", "Build exporter. Never edit vendor/.", "", {}});
    base.msgs.push_back({"assistant", "Decision: use rates_v2.json.", "", {}});
    const std::string pad(1200, 'a');
    for (int i = 0; i < 8; i++) {
        base.msgs.push_back({"user", "Step " + std::to_string(i), "", {}});
        base.msgs.push_back({"assistant", "Detail " + pad, "", {}});
    }

    // Under TONA_DETERMINISTIC=1, thinking effort reserve is disabled (0) so trigger stays bit-exact.
    {
        const EnvGuard g_det("TONA_DETERMINISTIC", "1");
        ContextHook det_hook(ctx, set);
        Request q = base;
        q.thinking = true;
        q.effort = "high";
        q.max_tokens = 4000;
        det_hook.rewrite(*ctx.active(), q);
        CHECK(det_hook.status()["compactions"].get<int64_t>() == 0);
    }

    // Outside deterministic mode, switching thinking Off -> High compacts proactively.
    {
        const EnvGuard g_det("TONA_DETERMINISTIC", nullptr);
        ContextHook hook(ctx, set);
        Request q_off = base;
        q_off.thinking = false;
        q_off.max_tokens = 1000;
        hook.rewrite(*ctx.active(), q_off);
        CHECK(hook.status()["compactions"].get<int64_t>() == 0);

        Request q_high = base;
        q_high.thinking = true;
        q_high.effort = "high";
        q_high.max_tokens = 4000;
        hook.rewrite(*ctx.active(), q_high);
        CHECK(hook.status()["compactions"].get<int64_t>() == 1);
    }
}

void test_session_scope_and_max_sessions_env() {
    {
        const EnvGuard g_ms("TONA_LOOKBACK_MAX_SESSIONS", nullptr);
        const auto s = ContextSettings::from_env(16384);
        CHECK(s.max_sessions >= 16 && s.max_sessions <= 32);
    }
    {
        const EnvGuard g_ms("TONA_LOOKBACK_MAX_SESSIONS", "48");
        CHECK(ContextSettings::from_env(16384).max_sessions == 48);
    }
    {
        const EnvGuard g_ms("TONA_LOOKBACK_MAX_SESSIONS", "0");
        CHECK(ContextSettings::from_env(16384).max_sessions == 1);
    }

    httplib::Request anon_req;
    const auto anon = session_scope_from_request(anon_req, json::object(), true);
    CHECK(anon.tenant_hash == 0);
    CHECK(anon.session_key.empty());

    httplib::Request oa_a;
    oa_a.set_header("Authorization", "Bearer key-alpha");
    const json oa_body_a = {{"user", "alice"}, {"prompt_cache_key", "cache-1"}};
    const auto sc_oa_a = session_scope_from_request(oa_a, oa_body_a, true);
    CHECK(sc_oa_a.tenant_hash != 0 && sc_oa_a.session_key == "cache-1");

    httplib::Request oa_b;
    oa_b.set_header("Authorization", "Bearer key-beta");
    const auto sc_oa_b = session_scope_from_request(oa_b, oa_body_a, true);
    CHECK(sc_oa_b.tenant_hash != 0 && sc_oa_b.tenant_hash != sc_oa_a.tenant_hash);

    httplib::Request oa_bob;
    oa_bob.set_header("Authorization", "Bearer key-alpha");
    const auto sc_oa_bob = session_scope_from_request(oa_bob, json{{"user", "bob"}}, true);
    CHECK(sc_oa_bob.tenant_hash != 0 && sc_oa_bob.tenant_hash != sc_oa_a.tenant_hash);

    oa_a.set_header("X-Tona-Session", "tona-chat-42");
    oa_a.set_header("X-Tona-Agent", "sub-1");
    CHECK(session_scope_from_request(oa_a, oa_body_a, true).session_key == "tona-chat-42:agent=sub-1");

    httplib::Request ant_req;
    ant_req.set_header("x-api-key", "key-alpha");
    ant_req.set_header("x-claude-code-session-id", "cc-sess-9");
    ant_req.set_header("x-claude-code-agent-id", "cc-agent-2");
    const auto sc_ant = session_scope_from_request(ant_req, json{{"metadata", {{"user_id", "alice"}}}}, false);
    CHECK(sc_ant.tenant_hash == sc_oa_a.tenant_hash);
    CHECK(sc_ant.session_key == "cc-sess-9:agent=cc-agent-2");
}

void test_rewrite_tenant_and_session_isolation() {
    httplib::Request req_a;
    req_a.set_header("Authorization", "Bearer key-alpha");
    req_a.set_header("X-Tona-Session", "s-1");
    req_a.set_header("X-Tona-Agent", "a-1");
    const auto sc_a = session_scope_from_request(req_a, json::object(), true);

    httplib::Request req_b;
    req_b.set_header("Authorization", "Bearer key-beta");
    req_b.set_header("X-Tona-Session", "s-1");
    req_b.set_header("X-Tona-Agent", "a-1");
    const auto sc_b = session_scope_from_request(req_b, json::object(), true);

    ServerContext ctx;
    ContextSettings set;
    set.mode = LookbackMode::On;
    set.summaries = false;
    set.persist = false;
    set.params.n_ctx = 2000;
    set.params.trigger = 0.50;
    set.params.summary_frac = 0.30;
    set.params.tail_frac = 0.25;
    ContextHook hook(ctx, set);

    Request q_a;
    q_a.msgs.push_back({"system", "System prompt.", "", {}});
    q_a.msgs.push_back({"user", "Hi. Rule: never edit secret_alpha/.", "", {}});
    q_a.msgs.push_back({"assistant", "Decision: use alpha_rates.json.", "", {}});
    const std::string pad(1200, 'z');
    for (int i = 0; i < 6; i++) {
        q_a.msgs.push_back({"user", "Step " + std::to_string(i), "", {}});
        q_a.msgs.push_back({"assistant", "Output " + pad, "", {}});
    }
    Request q_b = q_a;
    q_b.msgs[1].content = "Hi. Rule: never edit secret_beta/.";
    q_b.msgs[2].content = "Decision: use beta_rates.json.";

    hook.rewrite(*ctx.active(), q_a, sc_a);
    hook.rewrite(*ctx.active(), q_b, sc_b);
    CHECK(hook.status()["sessions"].get<size_t>() == 2);
    CHECK(q_a.msgs[1].content.contains("alpha_rates.json"));
    CHECK(!q_a.msgs[1].content.contains("beta_rates.json"));
    CHECK(q_b.msgs[1].content.contains("beta_rates.json"));
    CHECK(!q_b.msgs[1].content.contains("alpha_rates.json"));
}

void test_queued_coding_sse_keeps_foreground_guard_and_checks_tok() {
    ServerContext ctx;
    ctx.ready = true;
    ctx.scheduler.set_co_resident(false);
    ContextSettings set;
    set.mode = LookbackMode::On;
    set.summaries = false;
    set.persist = false;
    set.params.n_ctx = 4096;
    ctx.context = std::make_unique<ContextHook>(ctx, set);

    // Populate engine and chat but leave tok == nullptr to verify the !slot->tok guard in queued streams.
    tona::test::TempDir dir("ctx_hook_queued");
    ModelSlot& slot = *ctx.active();
    slot.model = tona::load_model(tona::test::lc::write_tiny_bolt(dir, "tiny.gguf"));
    slot.chat = &tona::server::chat_format(slot.model->chat_family());
    const tona::Tokenizer local_tok(slot.model->gguf());
    slot.backend = std::make_unique<tona::test::preempt::PreemptBackend>(1, tona::test::lc::VOCAB, 128, false);
    slot.gen = std::make_unique<Generator>(*slot.model, *slot.backend, nullptr, local_tok, *slot.chat);
    slot.engine = std::make_unique<Engine>(*slot.gen, local_tok);
    slot.tok.reset();

    const int port = ctx.svr.bind_to_any_port("127.0.0.1");
    ctx.opt.port = port;
    register_gate(ctx);
    register_openai_routes(ctx);
    register_anthropic_routes(ctx);
    std::thread srv([&] { ctx.svr.listen_after_bind(); });
    ctx.svr.wait_until_ready();

    auto run_case = [&](const char* path, const char* body_json) {
        auto app = std::make_unique<ModelScheduler::AppGuard>(ctx.scheduler.enter_app("app-model"));
        CHECK(ctx.scheduler.should_hold_coding());
        std::string resp_body;
        int status = 0;
        std::thread client([&] {
            httplib::Client cli("127.0.0.1", port);
            const httplib::Headers hdrs = {{"X-Tona-Project", "proj-a"}};
            if (auto r = cli.Post(path, hdrs, body_json, "application/json")) {
                status = r->status;
                resp_body = r->body;
            }
        });
        // Wait until queued coding SSE enters wait_coding_turn; ForegroundGuard must remain active while queued.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (ctx.scheduler.snapshot(false).coding_waiting == 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(ctx.scheduler.snapshot(false).coding_waiting == 1);
        CHECK(ctx.context->foreground_idle_ms() == -1);

        // Release app owner and yield to coding so queued stream wakes up, hits !slot->tok guard, and releases fg.
        app.reset();
        ctx.scheduler.yield_to_coding();
        client.join();
        CHECK(status == 200);
        CHECK(resp_body.contains("model engine not ready"));
        const auto rel_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (ctx.context->foreground_idle_ms() < 0 && std::chrono::steady_clock::now() < rel_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(ctx.context->foreground_idle_ms() >= 0);
    };

    run_case("/v1/chat/completions",
             R"({"model":"default","stream":true,"messages":[{"role":"user","content":"hi"}]})");
    run_case("/v1/messages",
             R"({"model":"default","stream":true,"max_tokens":16,"messages":[{"role":"user","content":"hi"}]})");

    ctx.svr.stop();
    if (srv.joinable()) srv.join();
    slot.reset_runtime();
}
}  // namespace

namespace tona::server::tests {
void test_graceful_shutdown_cancels_active_idle_job();
void test_lookback_compaction_image_mark_isolation();
void test_client_compaction_hook();
}  // namespace tona::server::tests

int main() {
    try {
        test_mode_parsing();
        test_never_wakes_unloaded_model();
        test_yields_on_foreground_and_cancel();
        test_yields_when_unload_pending();
        test_rewrite_and_status();
        test_idle_request_json_schema();
        test_effort_switch_and_deterministic_reserve();
        test_session_scope_and_max_sessions_env();
        test_rewrite_tenant_and_session_isolation();
        test_queued_coding_sse_keeps_foreground_guard_and_checks_tok();
        tona::server::tests::test_graceful_shutdown_cancels_active_idle_job();
        tona::server::tests::test_lookback_compaction_image_mark_isolation();
        tona::server::tests::test_client_compaction_hook();
        std::puts("test_context_hook: all checks passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_context_hook exception: %s\n", e.what());
        return 1;
    }
}
