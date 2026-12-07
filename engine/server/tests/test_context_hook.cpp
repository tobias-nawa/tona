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

#include "server/context/context_hook.h"
#include "server/request_options.h"
#include "server/schema/json_schema.h"
#include "server/server_context.h"

namespace {

using namespace tona::server;

void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr)

void test_mode_parsing() {
    CHECK(parse_lookback_mode(nullptr) == LookbackMode::Off);
    CHECK(parse_lookback_mode("") == LookbackMode::Off);
    CHECK(parse_lookback_mode("0") == LookbackMode::Off);
    CHECK(parse_lookback_mode("off") == LookbackMode::Off);
    CHECK(parse_lookback_mode("auto") == LookbackMode::Auto);
    CHECK(parse_lookback_mode("AUTO") == LookbackMode::Auto);
    CHECK(parse_lookback_mode("1") == LookbackMode::On);
    CHECK(parse_lookback_mode("on") == LookbackMode::On);
    CHECK(std::string(lookback_mode_name(LookbackMode::Off)) == "off");
    CHECK(std::string(lookback_mode_name(LookbackMode::Auto)) == "auto");
    CHECK(std::string(lookback_mode_name(LookbackMode::On)) == "on");
    const auto env_s = ContextSettings::from_env(16384);
    CHECK(env_s.params.n_ctx == 16384);
}

void test_never_wakes_unloaded_model() {
    ServerContext ctx;
    std::atomic<int> loads{0};
    LifecycleConfig lcfg;
    lcfg.lazy_load = true;
    ctx.active().lifecycle = std::make_unique<ModelLifecycle>(lcfg, [&] { loads++; }, [] {});

    ContextSettings set;
    set.mode = LookbackMode::Auto;
    set.idle_s = 0.0;
    set.params.n_ctx = 4096;
    ContextHook hook(ctx, set);

    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    CHECK(loads.load() == 0);
    CHECK(!hook.can_run_background(ctx.active()));
    CHECK(ctx.active().lifecycle->state() == ModelState::Unloaded);
}

void test_yields_on_foreground_and_cancel() {
    ServerContext ctx;
    ContextSettings set;
    set.mode = LookbackMode::On;
    set.idle_s = 0.0;
    set.summaries = false;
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
    ctx.active().lifecycle = std::make_unique<ModelLifecycle>(lcfg, [] {}, [] {});
    CHECK(ctx.active().lifecycle->load_now().empty());

    ContextSettings set;
    set.mode = LookbackMode::On;
    set.idle_s = 0.0;
    set.params.n_ctx = 4096;
    ContextHook hook(ctx, set);

    auto res = ctx.active().lifecycle->acquire_lease();
    CHECK(static_cast<bool>(res));
    CHECK(!ctx.active().lifecycle->request_unload());
    CHECK(ctx.active().lifecycle->snapshot().unload_pending);
    CHECK(!hook.can_run_background(ctx.active()));
    res.lease.release();
}

void test_rewrite_and_status() {
    ServerContext ctx;
    ContextSettings set;
    set.mode = LookbackMode::On;
    set.summaries = false;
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

    hook.rewrite(ctx.active(), q);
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

}  // namespace

int main() {
    try {
        test_mode_parsing();
        test_never_wakes_unloaded_model();
        test_yields_on_foreground_and_cancel();
        test_yields_when_unload_pending();
        test_rewrite_and_status();
        test_idle_request_json_schema();
        std::puts("test_context_hook: all checks passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_context_hook exception: %s\n", e.what());
        return 1;
    }
}
