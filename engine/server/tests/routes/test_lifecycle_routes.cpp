// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for lifecycle HTTP routes (/status, /health, /v1/models, /admin/load, /admin/unload, /admin/switch,
// /admin/models/refresh) and acquire_request_lease() in routes_common.cpp.
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/server_context.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/gate_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace tona::server;
using tona::test::Gate;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("failed: %s\n", what);
        fails++;
    }
}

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
    auto lease = acquire_request_lease(*ts.ctx.active(), res, true);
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

// Raw bytes from a client header or a GGUF name must not turn /health or /v1/models into a 500
void check_invalid_utf8_stays_servable(TestServer& ts, httplib::Client& cli) {
    auto guard = ts.ctx.coding.enter("m", "proj\xFC");
    auto h = cli.Get("/health");
    check(h && h->status == 200 && json::parse(h->body)["coding_project"] == "proj\xEF\xBF\xBD", "health, bad project");
    ts.ctx.pool.set_slot_identity(*ts.ctx.active(), "x", "name\xFC (local)");
    auto m = cli.Get("/v1/models", httplib::Headers{{"x-api-key", "secret"}});
    check(m && m->status == 200, "models answers with a non-UTF-8 display name");
}

void test_on_demand_status_health_models_and_admin() {
    std::atomic<bool> fail_load{true};
    TestServer ts;
    ts.ctx.opt.api_key = "secret";
    ts.ctx.opt.ctx = 32768;
    ts.ctx.opt.lazy_load = true;
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    ts.ctx.active()->lifecycle = std::make_unique<ModelLifecycle>(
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
    check_invalid_utf8_stays_servable(ts, cli);

    {
        auto lease = ts.ctx.active()->lifecycle->try_lease();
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
    ts.ctx.active()->lifecycle = std::make_unique<ModelLifecycle>(
        cfg,
        [&] {
            if (fail_load) throw std::runtime_error("no vram");
            gate.enter_and_wait();
        },
        [] {});
    ts.start();

    httplib::Client cli("127.0.0.1", ts.port);
    std::thread loader([&] { ts.ctx.active()->lifecycle->load_now(); });
    gate.wait_entered();
    auto h_load = cli.Get("/health");
    check(h_load && h_load->status == 503, "health returns 503 while loading");
    auto m_load = cli.Get("/v1/models");
    check(m_load && m_load->status == 503, "models returns 503 while loading");
    gate.release();
    loader.join();

    // acquire_request_lease succeeds when loaded
    httplib::Response ok_res;
    auto ok_lease = acquire_request_lease(*ts.ctx.active(), ok_res, true);
    check(ok_lease != nullptr, "acquire_request_lease returns lease when loaded");
    ok_lease.reset();

    // Unload, then fail next load -> 503 in both OpenAI and Anthropic formats and via HTTP routes
    ts.ctx.active()->lifecycle->request_unload();
    fail_load = true;
    httplib::Response oai_res, ant_res;
    check(acquire_request_lease(*ts.ctx.active(), oai_res, true) == nullptr && oai_res.status == 503,
          "acquire_request_lease OpenAI 503");
    check(acquire_request_lease(*ts.ctx.active(), ant_res, false) == nullptr && ant_res.status == 503,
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
    ts.ctx.active()->lifecycle = std::make_unique<ModelLifecycle>(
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
    ModelSlot& slot = *ts.ctx.active();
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

    const httplib::Headers agent_hdr = {{"X-Tona-Project", "demo"}};
    auto r_cnt = cli.Post("/v1/messages/count_tokens", ant_plain, "application/json");
    check(r_cnt && r_cnt->status == 200, "/v1/messages/count_tokens succeeds on loaded slot");
    auto r_ap = cli.Post("/v1/messages", agent_hdr, ant_plain, "application/json");
    check(r_ap && r_ap->status == 200 && !ts.ctx.coding.active(), "/v1/messages plain end_turn clears coding_active");
    auto r_as = cli.Post("/v1/messages", agent_hdr, ant_stream, "application/json");
    check(r_as && r_as->status == 200 && !ts.ctx.coding.active(), "/v1/messages stream end_turn clears coding_active");
    auto r_op = cli.Post("/v1/chat/completions", agent_hdr, oai_plain, "application/json");
    check(r_op && r_op->status == 200 && !ts.ctx.coding.active(),
          "/v1/chat/completions plain stop clears coding_active");
    auto r_os = cli.Post("/v1/chat/completions", agent_hdr, oai_stream, "application/json");
    check(r_os && r_os->status == 200 && !ts.ctx.coding.active(),
          "/v1/chat/completions stream stop clears coding_active");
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
        ts.ctx.active()->lifecycle =
            std::make_unique<ModelLifecycle>(cfg, [&] { ts.ctx.ready = true; }, [&] { ts.ctx.ready = false; });
        ts.ctx.active()->lifecycle->load_now();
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

void check_multi_slot_models_list(httplib::Client& cli, const httplib::Headers& auth) {
    auto m0 = cli.Get("/v1/models", auth);
    check(m0 && m0->status == 200, "multi-slot /v1/models returns 200");
    const json mj = json::parse(m0->body);
    check(mj["data"].size() == 2, "multi-slot /v1/models lists both slots");
    const json& s0 = mj["data"][0];
    const json& s1 = mj["data"][1];
    check(s0["id"] == "coder-iq1_m" && s0["loaded"].get<bool>() && s0["active"].get<bool>(), "slot A active/loaded");
    check(s0["meta"]["n_ctx"] == 262144 && s1["meta"]["n_ctx"] == 65536, "slot n_ctx reported");
    // A backend that does not split reports the whole context as fast
    check(s0["meta"]["kv_fast_ctx"] == 262144 && s1["meta"]["kv_fast_ctx"] == 65536, "slot kv_fast_ctx reported");
    check(s1["id"] == "ornith-1.5-35b-a3b" && !s1["loaded"].get<bool>() && !s1["active"].get<bool>(), "slot B idle");
}

void check_admin_switch_errors_and_ok(httplib::Client& cli, const httplib::Headers& auth, std::atomic<bool>& fail_b,
                                      std::atomic<int>& unloads_a) {
    auto sw_unauth = cli.Post("/admin/switch", R"({"model":"ornith-1.5-35b-a3b"})", "application/json");
    check(sw_unauth && sw_unauth->status == 401, "/admin/switch requires API key");
    auto sw_bad = cli.Post("/admin/switch", auth, "{}", "application/json");
    check(sw_bad && sw_bad->status == 400, "/admin/switch returns 400 without model");
    auto sw_404 = cli.Post("/admin/switch", auth, R"({"model":"unknown"})", "application/json");
    check(sw_404 && sw_404->status == 404, "/admin/switch returns 404 for unknown model");

    fail_b = true;
    auto sw_503 = cli.Post("/admin/switch", auth, R"({"model":"ornith-1.5-35b-a3b"})", "application/json");
    check(sw_503 && sw_503->status == 503, "/admin/switch returns 503 on load failure");
    check(unloads_a == 1, "slot A unloaded before failed slot B load");
    fail_b = false;

    auto sw_ok = cli.Post("/admin/switch", auth, R"({"model":"ornith-1.5-35b-a3b"})", "application/json");
    check(sw_ok && sw_ok->status == 200, "/admin/switch succeeds live");
    const json swj = json::parse(sw_ok->body);
    check(swj["status"] == "switched", "/admin/switch status");
    check(swj["model"] == "ornith-1.5-35b-a3b", "/admin/switch model");
    check(swj["loaded"].get<bool>(), "/admin/switch loaded");
    check(swj["n_ctx"] == 65536, "/admin/switch n_ctx");
}

void check_post_switch_and_refresh(TestServer& ts, httplib::Client& cli, const httplib::Headers& auth,
                                   std::atomic<int>& loads_a, std::atomic<int>& unloads_b, std::atomic<int>& loads_b) {
    auto h = cli.Get("/health");
    check(h && h->status == 200, "/health ok");
    check(json::parse(h->body)["model"] == "ornith-1.5-35b-a3b", "/health reports switched active model");
    auto st = cli.Get("/status");
    check(st && st->status == 200, "/status ok");
    check(json::parse(st->body)["model_id"] == "ornith-1.5-35b-a3b", "/status reports switched active model");

    auto r_swap = cli.Post("/v1/messages/count_tokens", auth, R"({"model":"coder-iq1_m"})", "application/json");
    check(r_swap && r_swap->status == 400, "/v1/messages/count_tokens reached parse after hot-swap");
    check(unloads_b == 1 && loads_a == 2, "hot-swap unloaded B and reloaded A");
    auto r_alias = cli.Post("/v1/messages/count_tokens", auth, R"({"model":"claude-sonnet-4-5"})", "application/json");
    check(r_alias && r_alias->status == 400, "claude-* alias did not 404");
    check(loads_a == 2 && loads_b == 1, "claude-* alias stayed on active slot");

    auto ref_off = cli.Post("/admin/models/refresh", auth, "", "application/json");
    check(ref_off && ref_off->status == 501, "/admin/models/refresh returns 501 when unconfigured");
    ts.ctx.refresh_models = [&] {
        ts.ctx.pool.add("qwen4-35b-a3b");
        return size_t{1};
    };
    auto ref_on = cli.Post("/admin/models/refresh", auth, "", "application/json");
    check(ref_on && ref_on->status == 200, "/admin/models/refresh succeeds");
    const json rj = json::parse(ref_on->body);
    check(rj["added"] == 1 && rj["total"] == 3, "/admin/models/refresh registers new models live");
}

void test_multi_slot_models_switch_and_hot_swap_routes() {
    std::atomic<int> loads_a{0}, unloads_a{0}, loads_b{0}, unloads_b{0};
    std::atomic<bool> fail_b{false};
    TestServer ts;
    ts.ctx.opt.api_key = "secret";
    ts.ctx.opt.ctx = 131072;
    ts.ctx.opt.lazy_load = true;
    ts.ctx.pool.set_default_identity("coder-iq1_m", "Coder IQ1_M");
    ModelSlot& a = *ts.ctx.active();
    a.spec.n_ctx = 262144;
    ModelSlot& b = ts.ctx.pool.add("ornith-1.5-35b-a3b");
    b.display_name = "Ornith 1.5";
    b.spec.n_ctx = 65536;
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    a.lifecycle = std::make_unique<ModelLifecycle>(cfg, [&] { loads_a++; }, [&] { unloads_a++; });
    b.lifecycle = std::make_unique<ModelLifecycle>(
        cfg,
        [&] {
            if (fail_b) throw std::runtime_error("vram full");
            loads_b++;
        },
        [&] { unloads_b++; });
    check(a.lifecycle->load_now().empty(), "initial load of slot A");
    ts.start();

    httplib::Client cli("127.0.0.1", ts.port);
    const httplib::Headers auth = {{"x-api-key", "secret"}};
    check_multi_slot_models_list(cli, auth);
    check_admin_switch_errors_and_ok(cli, auth, fail_b, unloads_a);
    check_post_switch_and_refresh(ts, cli, auth, loads_a, unloads_b, loads_b);
    ts.ctx.pool.shutdown_all();
}

void test_coding_activity_tracker_and_switch_guard() {
    httplib::Request plain_req, proj_req, cc_req;
    proj_req.set_header("X-Tona-Project", "tona");
    cc_req.set_header("x-claude-code-session-id", "sess-1");
    check(!is_coding_agent_request(plain_req) && is_coding_agent_request(proj_req) && is_coding_agent_request(cc_req),
          "is_coding_agent_request matches agent headers");

    TestServer ts;
    ts.ctx.coding.set_cooldown(std::chrono::seconds(5));
    ts.ctx.pool.set_default_identity("coder-iq1_m", "Coder");
    ts.ctx.pool.add("ornith-1.5-35b-a3b");
    ts.ctx.ready = true;
    ts.start();
    httplib::Client cli("127.0.0.1", ts.port);

    {
        auto guard = ts.ctx.coding.enter("coder-iq1_m");
        CodingActivity::Guard moved;
        moved = std::move(guard);
        moved.mark_tool_use();
        check(json::parse(cli.Get("/status")->body)["coding_active"].get<bool>(), "coding_active in flight");
    }
    const json hj1 = json::parse(cli.Get("/health")->body);
    check(hj1["coding_active"].get<bool>() && hj1["coding_model"] == "coder-iq1_m", "tool_use arms cooldown");
    auto sw409 = cli.Post("/admin/switch", R"({"model":"ornith-1.5-35b-a3b","if_idle":true})", "application/json");
    check(sw409 && sw409->status == 409 && json::parse(sw409->body)["error"] == "coding_active", "if_idle returns 409");
    auto sw_force =
        cli.Post("/admin/switch", R"({"model":"ornith-1.5-35b-a3b","if_idle":true,"force":true})", "application/json");
    check(sw_force && sw_force->status == 200, "force overrides coding_active");

    {
        auto guard = ts.ctx.coding.enter("ornith-1.5-35b-a3b");
        check(ts.ctx.coding.active(), "coding_active during end_turn");
    }
    check(!ts.ctx.coding.active(), "end_turn clears coding_active immediately (0 s)");
    check(!json::parse(cli.Get("/status")->body)["coding_active"].get<bool>(), "status reports coding_active=false");
    auto sw_ok = cli.Post("/admin/switch", R"({"model":"coder-iq1_m","if_idle":true})", "application/json");
    check(sw_ok && sw_ok->status == 200, "if_idle switch succeeds once end_turn clears cooldown");
}

void test_setup_server_pool_catalog_and_dir() {
    tona::test::TempDir dir("setup_pool");
    const std::filesystem::path m1 = dir.path() / "m1/a.gguf", m2 = dir.path() / "m2/b.gguf";
    std::filesystem::create_directories(m1.parent_path());
    std::filesystem::create_directories(m2.parent_path());
    std::ofstream(m1) << "a";
    std::ofstream(m2) << "b";

    ServerContext ctx;
    ctx.opt.models_dir = dir.path().string(), ctx.opt.mtp_path = "mtp.gguf", ctx.opt.ctx = 65536;
    int attached = 0;
    setup_server_pool(ctx, m1.string(), [&](ModelSlot&, bool) { attached++; });
    check(attached == 2 && ctx.pool.size() == 2 && ctx.active()->spec.drafter_flag == "--mtp", "setup models_dir");
    check(ctx.refresh_models && ctx.refresh_models() == 0, "refresh_models idempotent");

    ServerContext ctx2;
    ctx2.opt.dflash_path = "df.gguf";
    const std::filesystem::path cat = dir.path() / "cat.json";
    std::ofstream(cat) << json::array({{{"id", "m1"}, {"model_path", m1.string()}},
                                       {{"id", "m2"}, {"model_path", m2.string()}}})
                              .dump();
    ctx2.opt.models_catalog_path = cat.string();
    setup_server_pool(ctx2, m1.string(), [&](ModelSlot&, bool) {});
    check(ctx2.pool.size() == 2 && ctx2.active()->spec.drafter_flag == "--dflash", "setup array JSON catalog");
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
        test_multi_slot_models_switch_and_hot_swap_routes();
        test_coding_activity_tracker_and_switch_guard();
        test_setup_server_pool_catalog_and_dir();
        return fails ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("exception: %s\n", e.what());
        return 1;
    }
}
