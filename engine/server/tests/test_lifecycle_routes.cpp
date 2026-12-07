// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for lifecycle HTTP routes (/status, /health, /v1/models, /admin/load, /admin/unload) and
// acquire_request_lease() in routes_common.cpp.
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/server_context.h"
#include "server/tests/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace tona::server;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("failed: %s\n", what);
        fails++;
    }
}

struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    bool entered = false;
    bool open = false;

    void enter_and_wait() {
        std::unique_lock lk(mu);
        entered = true;
        cv.notify_all();
        cv.wait(lk, [&] { return open; });
    }
    void wait_entered() {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return entered; });
    }
    void release() {
        {
            std::lock_guard lk(mu);
            open = true;
        }
        cv.notify_all();
    }
};

struct TestServer {
    ServerContext ctx;
    int port = 0;
    std::thread th;

    void start() {
        port = ctx.svr.bind_to_any_port("127.0.0.1");
        ctx.opt.port = port;
        register_gate(ctx);
        register_status_routes(ctx);
        register_anthropic_routes(ctx);
        register_openai_routes(ctx);
        th = std::thread([this] { ctx.svr.listen_after_bind(); });
        ctx.svr.wait_until_ready();
    }

    ~TestServer() {
        ctx.svr.stop();
        if (th.joinable()) th.join();
    }
};

void test_disabled_lifecycle_routes() {
    TestServer ts;
    ts.start();
    httplib::Client cli("127.0.0.1", ts.port);

    auto r1 = cli.Post("/admin/load", "", "application/json");
    check(r1 && r1->status == 501, "admin/load returns 501 when lifecycle disabled");
    auto r2 = cli.Post("/admin/unload", "", "application/json");
    check(r2 && r2->status == 501, "admin/unload returns 501 when lifecycle disabled");

    httplib::Response res;
    auto lease = acquire_request_lease(ts.ctx.active(), res, true);
    check(lease != nullptr, "acquire_request_lease succeeds when lifecycle disabled");
}

void check_unloaded_routes(httplib::Client& cli, const httplib::Headers& auth) {
    auto unauth = cli.Post("/admin/load", "", "application/json");
    check(unauth && unauth->status == 401, "admin/load requires API key");
    auto st0 = cli.Get("/status");
    check(st0 && st0->status == 200 && json::parse(st0->body)["state"] == "unloaded", "status shows unloaded");
    auto h0 = cli.Get("/health");
    check(h0 && h0->status == 200 && json::parse(h0->body)["status"] == "idle", "health shows idle when unloaded");
    auto m0 = cli.Get("/v1/models", auth);
    check(m0 && m0->status == 200 && !json::parse(m0->body)["data"][0]["vision"]["loaded"].get<bool>(),
          "models answers while unloaded");
}

void test_on_demand_status_health_models_and_admin() {
    std::atomic<bool> fail_load{true};
    TestServer ts;
    ts.ctx.opt.api_key = "secret";
    ts.ctx.opt.ctx = 32768;
    ts.ctx.opt.lazy_load = true;
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    ts.ctx.active().lifecycle = std::make_unique<ModelLifecycle>(
        cfg,
        [&] {
            if (fail_load) throw std::runtime_error("load boom");
        },
        [] {});
    ts.start();

    httplib::Client cli("127.0.0.1", ts.port);
    const httplib::Headers auth = {{"x-api-key", "secret"}};
    check_unloaded_routes(cli, auth);

    auto lf = cli.Post("/admin/load", auth, "", "application/json");
    check(lf && lf->status == 503, "admin/load returns 503 on load failure");

    fail_load = false;
    auto lok = cli.Post("/admin/load", auth, "", "application/json");
    check(lok && lok->status == 200 && json::parse(lok->body)["status"] == "loaded", "admin/load succeeds");
    auto h1 = cli.Get("/health");
    check(h1 && h1->status == 200 && json::parse(h1->body)["status"] == "ok", "health shows ok when loaded");
    auto st1 = cli.Get("/status");
    check(st1 && st1->status == 200 && json::parse(st1->body)["ready"].get<bool>(), "status shows ready");

    {
        auto lease = ts.ctx.active().lifecycle->try_lease();
        auto u_busy = cli.Post("/admin/unload", auth, "", "application/json");
        check(u_busy && u_busy->status == 202 && json::parse(u_busy->body)["status"] == "unloading_when_idle",
              "admin/unload returns 202 while busy");
    }
    auto u_idle = cli.Post("/admin/unload", auth, "", "application/json");
    check(u_idle && u_idle->status == 200 && json::parse(u_idle->body)["status"] == "unloaded",
          "admin/unload returns 200 when idle");
}

void test_loading_503_and_acquire_request_lease() {
    Gate gate;
    std::atomic<bool> fail_load{false};
    TestServer ts;
    ts.ctx.opt.lazy_load = true;
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    ts.ctx.active().lifecycle = std::make_unique<ModelLifecycle>(
        cfg,
        [&] {
            if (fail_load) throw std::runtime_error("no vram");
            gate.enter_and_wait();
        },
        [] {});
    ts.start();

    httplib::Client cli("127.0.0.1", ts.port);
    std::thread loader([&] { ts.ctx.active().lifecycle->load_now(); });
    gate.wait_entered();
    auto h_load = cli.Get("/health");
    check(h_load && h_load->status == 503, "health returns 503 while loading");
    auto m_load = cli.Get("/v1/models");
    check(m_load && m_load->status == 503, "models returns 503 while loading");
    gate.release();
    loader.join();

    // acquire_request_lease succeeds when loaded
    httplib::Response ok_res;
    auto ok_lease = acquire_request_lease(ts.ctx.active(), ok_res, true);
    check(ok_lease != nullptr, "acquire_request_lease returns lease when loaded");
    ok_lease.reset();

    // Unload, then fail next load -> 503 in both OpenAI and Anthropic formats and via HTTP routes
    ts.ctx.active().lifecycle->request_unload();
    fail_load = true;
    httplib::Response oai_res, ant_res;
    check(acquire_request_lease(ts.ctx.active(), oai_res, true) == nullptr && oai_res.status == 503,
          "acquire_request_lease OpenAI 503");
    check(acquire_request_lease(ts.ctx.active(), ant_res, false) == nullptr && ant_res.status == 503,
          "acquire_request_lease Anthropic 503");
    auto r_msg = cli.Post("/v1/messages", "{}", "application/json");
    check(r_msg && r_msg->status == 503, "/v1/messages returns 503 when on-demand load fails");
    auto r_cnt = cli.Post("/v1/messages/count_tokens", "{}", "application/json");
    check(r_cnt && r_cnt->status == 503, "/v1/messages/count_tokens returns 503 when on-demand load fails");
    auto r_oai = cli.Post("/v1/chat/completions", "{}", "application/json");
    check(r_oai && r_oai->status == 503, "/v1/chat/completions returns 503 when on-demand load fails");
    auto r_wm_bad = cli.Post("/v1/watermark/detect", "{}", "application/json");
    check(r_wm_bad && r_wm_bad->status == 400, "/v1/watermark/detect returns 400 on missing text");
    auto r_wm_503 = cli.Post("/v1/watermark/detect", R"({"text":"hello world"})", "application/json");
    check(r_wm_503 && r_wm_503->status == 503, "/v1/watermark/detect acquires lease and returns 503 on load failure");

    // Multi-model pool returns 404 for unknown model IDs in both OpenAI and Anthropic formats
    ts.ctx.pool.set_default_identity("coder", "Coder");
    ts.ctx.pool.add("ornith");
    auto r_404_oai = cli.Post("/v1/chat/completions", R"({"model":"missing"})", "application/json");
    check(r_404_oai && r_404_oai->status == 404, "/v1/chat/completions returns 404 for unknown model");
    auto r_404_ant = cli.Post("/v1/messages", R"({"model":"missing"})", "application/json");
    check(r_404_ant && r_404_ant->status == 404, "/v1/messages returns 404 for unknown model");
    auto r_404_cnt = cli.Post("/v1/messages/count_tokens", R"({"model":"missing"})", "application/json");
    check(r_404_cnt && r_404_cnt->status == 404, "/v1/messages/count_tokens returns 404 for unknown model");
}

void test_watermark_detect_triggers_on_demand_load() {
    std::atomic<int> loads{0};
    TestServer ts;
    ts.ctx.opt.lazy_load = true;
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    ts.ctx.active().lifecycle = std::make_unique<ModelLifecycle>(
        cfg,
        [&] {
            loads++;
            ts.ctx.ready = true;
        },
        [&] { ts.ctx.ready = false; });
    ts.start();
    httplib::Client cli("127.0.0.1", ts.port);
    // Triggers on-demand load through acquire_request_lease; returns 503 cleanly when tok is null (no UAF)
    auto r = cli.Post("/v1/watermark/detect", R"({"text":"hello"})", "application/json");
    check(loads == 1 && r && r->status == 503, "/v1/watermark/detect loads on demand via lifecycle lease");
}

void test_loaded_chat_and_messages_routes() {
    tona::test::TempDir dir("lifecycle_routes");
    const std::string path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    TestServer ts;
    ModelSlot& slot = ts.ctx.active();
    slot.model = tona::load_model(path);
    slot.chat = &tona::server::chat_format(slot.model->chat_family());
    slot.tok = std::make_unique<tona::Tokenizer>(slot.model->gguf());
    slot.backend = std::make_unique<tona::test::preempt::PreemptBackend>(2, tona::test::lc::VOCAB, 128, false);
    const tona::backend::BackendBase* base = slot.backend.get();
    check(base->modality() == tona::backend::Modality::Text, "TextBackend reports Text modality");
    slot.gen = std::make_unique<Generator>(*slot.model, *slot.backend, nullptr, *slot.tok, *slot.chat);
    slot.engine = std::make_unique<Engine>(*slot.gen, *slot.tok);
    ts.ctx.ready = true;
    ts.start();

    httplib::Client cli("127.0.0.1", ts.port);
    const std::string ant_plain = R"({"model":"default","max_tokens":2,"messages":[{"role":"user","content":"hi"}]})";
    const std::string ant_stream =
        R"({"model":"default","max_tokens":2,"stream":true,"messages":[{"role":"user","content":"hi"}]})";
    const std::string oai_plain = R"({"model":"default","max_tokens":2,"messages":[{"role":"user","content":"hi"}]})";
    const std::string oai_stream =
        R"({"model":"default","max_tokens":2,"stream":true,"messages":[{"role":"user","content":"hi"}]})";

    auto r_cnt = cli.Post("/v1/messages/count_tokens", ant_plain, "application/json");
    check(r_cnt && r_cnt->status == 200, "/v1/messages/count_tokens succeeds on loaded slot");
    auto r_ap = cli.Post("/v1/messages", ant_plain, "application/json");
    check(r_ap && r_ap->status == 200, "/v1/messages plain succeeds on loaded slot");
    auto r_as = cli.Post("/v1/messages", ant_stream, "application/json");
    check(r_as && r_as->status == 200, "/v1/messages stream succeeds on loaded slot");
    auto r_op = cli.Post("/v1/chat/completions", oai_plain, "application/json");
    check(r_op && r_op->status == 200, "/v1/chat/completions plain succeeds on loaded slot");
    auto r_os = cli.Post("/v1/chat/completions", oai_stream, "application/json");
    check(r_os && r_os->status == 200, "/v1/chat/completions stream succeeds on loaded slot");
    slot.reset_runtime();
}

void test_lan_status_auth_and_unload_gate() {
    const std::string kGood = "local-unit-check-1111";
    const std::string kBad = "local-unit-check-0000";
    // Non-loopback bind requires API key on /status; constant-time SHA-256 compare rejects wrong length & wrong key
    {
        TestServer ts;
        ts.ctx.opt.host = "0.0.0.0";
        ts.ctx.opt.api_key = kGood;
        ts.ctx.ready = true;
        ts.start();
        httplib::Client cli("127.0.0.1", ts.port);
        auto r_none = cli.Get("/status");
        check(r_none && r_none->status == 401, "LAN /status rejects missing key");
        auto r_short = cli.Get("/status", httplib::Headers{{"x-api-key", "short"}});
        check(r_short && r_short->status == 401, "LAN /status rejects wrong-length key");
        auto r_wrong = cli.Get("/status", httplib::Headers{{"x-api-key", kBad}});
        check(r_wrong && r_wrong->status == 401, "LAN /status rejects same-length wrong key");
        auto r_ok = cli.Get("/status", httplib::Headers{{"x-api-key", kGood}});
        check(r_ok && r_ok->status == 200, "LAN /status accepts valid x-api-key");
        auto r_bearer = cli.Get("/status", httplib::Headers{{"Authorization", "Bearer " + kGood}});
        check(r_bearer && r_bearer->status == 200, "LAN /status accepts valid Bearer key");
    }
    // Loopback /status stays open even with api_key set; /health bypasses gate after /admin/unload without --lazy-load
    {
        TestServer ts;
        ts.ctx.opt.host = "127.0.0.1";
        ts.ctx.opt.api_key = kGood;
        LifecycleConfig cfg;
        cfg.lazy_load = false;
        ts.ctx.active().lifecycle =
            std::make_unique<ModelLifecycle>(cfg, [&] { ts.ctx.ready = true; }, [&] { ts.ctx.ready = false; });
        ts.ctx.active().lifecycle->load_now();
        ts.start();
        httplib::Client cli("127.0.0.1", ts.port);
        auto r_st = cli.Get("/status");
        check(r_st && r_st->status == 200, "loopback /status stays unauthenticated");
        auto r_un = cli.Post("/admin/unload", httplib::Headers{{"x-api-key", kGood}}, "", "application/json");
        check(r_un && r_un->status == 200, "/admin/unload succeeds");
        auto r_hl = cli.Get("/health");
        check(r_hl && r_hl->status == 200, "/health bypasses gate after /admin/unload even when lazy_load=false");
    }
}

}  // namespace

int main() {
    try {
        test_disabled_lifecycle_routes();
        test_on_demand_status_health_models_and_admin();
        test_loading_503_and_acquire_request_lease();
        test_watermark_detect_triggers_on_demand_load();
        test_loaded_chat_and_messages_routes();
        test_lan_status_auth_and_unload_gate();
        return fails ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("exception: %s\n", e.what());
        return 1;
    }
}
