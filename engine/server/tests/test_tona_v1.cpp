// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for Tona API v1 (#69): /tona/v1/status, /tona/v1/capabilities, /tona/v1/models/* (including
// X-Tona-Admin-Confirm guard), /tona/v1/scheduler/yield, /tona/v1/jobs/*, and /tona/v1/context/ledger.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "context/persist.h"
#include "media/audio/service.h"
#include "server/server_context.h"
#include "server/tona_v1/ledger_export.h"
#include "server/tona_v1/routes_v1.h"

namespace fs = std::filesystem;
using namespace tona::server;

namespace {

int g_fails = 0;

void check(bool ok, const char* expr, int line) {
    if (!ok) {
        fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        g_fails++;
    }
}

#define EXPECT(x) check(static_cast<bool>(x), #x, __LINE__)

class FakeAudioBackend final : public tona::audio::AudioBackend {
public:
    tona::audio::AudioResult<tona::audio::TranscriptionResult> transcribe(
        const std::vector<float>&, const tona::audio::TranscribeRequest&) override {
        return {};
    }
    tona::audio::AudioResult<std::vector<tona::audio::SpeakerSpan>> diarize(const std::vector<float>&, int) override {
        return {};
    }
};

struct TestServer {
    ServerContext ctx;
    int port = 0;
    std::thread th;

    void start() {
        register_gate(ctx);
        register_status_routes(ctx);
        register_tona_v1_routes(ctx);
        port = ctx.svr.bind_to_any_port("127.0.0.1");
        EXPECT(port > 0);
        ctx.opt.port = port;
        th = std::thread([this] { ctx.svr.listen_after_bind(); });
        for (int i = 0; i < 100 && !ctx.svr.is_running(); i++)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    ~TestServer() {
        ctx.context.reset();
        ctx.scheduler.shutdown();
        ctx.svr.stop();
        if (th.joinable()) th.join();
        ctx.pool.shutdown_all();
    }
};

void test_job_store_lifecycle_and_bounds() {
    JobStore store(2);
    std::shared_ptr<std::atomic<bool>> cancel_flag;
    const std::string j1 = store.create("transcription", "Meeting.wav", "queued", &cancel_flag);
    EXPECT(!j1.empty() && cancel_flag && !cancel_flag->load());
    EXPECT(store.active_count() == 1);

    EXPECT(store.start(j1, "decoding"));
    EXPECT(store.update_progress(j1, 0.5, "transcribing"));
    EXPECT(store.update_progress(j1, 2.5, "clamped"));
    auto s1 = store.get(j1);
    EXPECT(s1 && s1->status == BgJobStatus::Running && s1->progress == 1.0);
    EXPECT(store.update_progress(j1, std::nan(""), "nan-clamped"));
    s1 = store.get(j1);
    EXPECT(s1 && s1->progress == 0.0);

    EXPECT(store.complete(j1, {{"text", "hello"}}, "done"));
    EXPECT(!store.start(j1));
    EXPECT(store.cancel(j1) == CancelJobResult::AlreadyFinished);
    EXPECT(store.active_count() == 0);

    std::shared_ptr<std::atomic<bool>> c2;
    const std::string j2 = store.create("document_ingest", "Spec.pdf", "", &c2);
    EXPECT(store.cancel(j2) == CancelJobResult::Cancelled);
    EXPECT(c2 && c2->load());
    EXPECT(store.cancel("job-missing") == CancelJobResult::NotFound);

    const std::string j3 = store.create("index_build", "Workspace");
    EXPECT(store.fail(j3, "disk full"));
    const std::string active_job = store.create("vision", "Page 1");
    const std::string j4 = store.create("custom", "Cleanup");
    EXPECT(store.complete(j4, json::object()));

    // Max finished = 2: active_job stays, oldest finished (j1, j2) pruned, newest finished (j3, j4) kept.
    EXPECT(store.active_count() == 1);
    EXPECT(!store.get(j1).has_value() && !store.get(j2).has_value());
    EXPECT(store.get(j3).has_value() && store.get(j4).has_value() && store.get(active_job).has_value());
    EXPECT(store.list("failed", "").size() == 1);
    EXPECT(store.list("", "vision").size() == 1);
    // Cap active/queued jobs and clamp oversized label/message fields.
    JobStore capped(4, 2);
    const std::string c1 = capped.create("custom", std::string(400, 'a'), std::string(5000, 'b'));
    const auto c1_snap = capped.get(c1);
    EXPECT(!c1.empty() && c1_snap.has_value() && c1_snap->label.size() == JobStore::kMaxLabelBytes &&
           c1_snap->message.size() == JobStore::kMaxMessageBytes);
    EXPECT(!capped.create("custom", "second").empty());
    EXPECT(capped.create("custom", "third").empty());
    store.clear();
    EXPECT(store.list().empty());
}

void verify_capabilities_skills(const json& sk) {
    for (const char* k :
         {"coding", "knowledge", "documents", "vision", "transcription", "diarization", "lookback", "scheduler"})
        EXPECT(sk[k]["available"] == true);
    EXPECT(sk["embeddings"]["available"] == false);
    EXPECT(sk["embeddings"].contains("reason"));
}

json expect_status(const httplib::Result& r, int code) {
    EXPECT(r != nullptr);
    if (!r) return json::object();
    EXPECT(r->status == code);
    return json::parse(r->body, nullptr, false);
}

void test_status_capabilities_and_auth() {
    TestServer srv;
    const std::string test_key(20, 'k');
    srv.ctx.opt.api_key = test_key;
    srv.ctx.opt.server_version = "0.9.1";
    srv.ctx.opt.backend = "cpu";
    srv.ctx.ready = true;
    srv.ctx.audio = std::make_shared<tona::audio::AudioService>(std::make_shared<FakeAudioBackend>());

    LifecycleConfig lcfg;
    lcfg.lazy_load = true;
    ModelSlot& coder = *srv.ctx.pool.active();
    srv.ctx.pool.set_default_identity("inkling-2-mini", "Inkling 2 Mini");
    coder.lifecycle = std::make_unique<ModelLifecycle>(lcfg, [] {}, [] {}, [] {});
    (void)coder.lifecycle->load_now();

    ModelSlot& docs = srv.ctx.pool.add("custom-ocr-slot");
    docs.display_name = "Custom Doc Model";
    docs.task = "documents";
    docs.spec.mmproj_path = "models/mmproj.gguf";
    docs.lifecycle = std::make_unique<ModelLifecycle>(lcfg, [] {}, [] {}, [] {});

    ContextSettings cs;
    cs.mode = LookbackMode::On;
    cs.persist = false;
    cs.summaries = false;
    srv.ctx.context = std::make_unique<ContextHook>(srv.ctx, cs);
    srv.start();

    httplib::Client cli("127.0.0.1", srv.port);
    // /tona/v1/status and /tona/v1/capabilities stay readable on loopback without API key.
    const json st = expect_status(cli.Get("/tona/v1/status"), 200);
    EXPECT(st["api_version"] == "1" && st["version"] == "0.9.1" && st["ready"] == true && st["state"] == "loaded");
    EXPECT(st["model"]["id"] == "inkling-2-mini" && st["model"]["task"] == "coding");
    EXPECT(st.contains("scheduler") && st.contains("lookback") && st.contains("lifecycle") && st["jobs_active"] == 0);

    const json cap = expect_status(cli.Get("/tona/v1/capabilities"), 200);
    EXPECT(cap["api_version"] == "1" && cap["version"] == "0.9.1" && cap["backend"] == "cpu");
    EXPECT(cap["hardware"].contains("ram_total_bytes") && cap["hardware"].contains("vram_total_bytes"));
    EXPECT(cap["models"].size() == 2 && cap["models"][1]["task"] == "documents");
    verify_capabilities_skills(cap["skills"]);

    // Protected endpoints require API key when configured.
    (void)expect_status(cli.Get("/tona/v1/models"), 401);
    const json ml = expect_status(cli.Get("/tona/v1/models", httplib::Headers{{"x-api-key", test_key}}), 200);
    EXPECT(ml["api_version"] == "1" && ml["active_model"] == "inkling-2-mini" && ml["models"].size() == 2);
    EXPECT(ml["models"][1]["id"] == "custom-ocr-slot" && ml["models"][1]["task"] == "documents");
}

void test_capabilities_embeddings_only() {
    {
        TestServer srv;
        srv.ctx.audio_only = true;
        srv.ctx.ready = true;
        srv.ctx.audio = std::make_shared<tona::audio::AudioService>(std::make_shared<FakeAudioBackend>());
        srv.start();
        httplib::Client cli("127.0.0.1", srv.port);
        const json cap = expect_status(cli.Get("/tona/v1/capabilities"), 200);
        EXPECT(cap["models"].empty() && cap["skills"]["transcription"]["available"] == true);
        EXPECT(cap["skills"]["coding"]["available"] == false && cap["skills"]["scheduler"]["available"] == false);
    }
    TestServer srv;
    srv.ctx.embedding = true;
    srv.ctx.opt.vision = false;
    srv.ctx.opt.models_dir = "/nonexistent/tona-v1-empty-models";
    srv.ctx.ready = true;
    srv.ctx.pool.set_default_identity("qwen3-embed", "Qwen3 Embed");
    srv.start();

    httplib::Client cli("127.0.0.1", srv.port);
    auto r = cli.Get("/tona/v1/capabilities");
    EXPECT(r && r->status == 200);
    const json cap = json::parse(r->body);
    const json& sk = cap["skills"];
    EXPECT(sk["embeddings"]["available"] == true);
    EXPECT(sk["coding"]["available"] == false && sk["coding"].contains("reason"));
    EXPECT(sk["knowledge"]["available"] == false);
    EXPECT(sk["vision"]["available"] == false && sk["vision"]["reason"] == "vision disabled");
    EXPECT(sk["lookback"]["available"] == false && sk["scheduler"]["available"] == false);
    EXPECT(sk["transcription"]["available"] == false && sk["transcription"].contains("reason"));
    EXPECT(sk["diarization"]["available"] == false && sk["diarization"].contains("reason"));
}

void test_control_and_admin_confirm_guard() {
    TestServer srv;
    srv.ctx.ready = true;
    std::atomic<int> unloads_b{0};
    LifecycleConfig lcfg;
    lcfg.lazy_load = true;
    ModelSlot& a = *srv.ctx.pool.active();
    srv.ctx.pool.set_default_identity("inkling-2-mini", "Inkling 2 Mini");
    a.lifecycle = std::make_unique<ModelLifecycle>(lcfg, [] {}, [] {}, [] {});
    (void)a.lifecycle->load_now();
    ModelSlot& b = srv.ctx.pool.add("ornith-1.5");
    b.display_name = "Ornith 1.5";
    b.lifecycle = std::make_unique<ModelLifecycle>(lcfg, [] {}, [&] { unloads_b++; }, [] {});
    srv.start();

    httplib::Client cli("127.0.0.1", srv.port);
    // Switch while coding active with if_idle -> 409 coding_active + X-Tona-Error-Code header
    {
        auto cg = srv.ctx.coding.enter("inkling-2-mini", "tona");
        auto r_conflict =
            cli.Post("/tona/v1/models/switch", R"({"model":"ornith-1.5","if_idle":true})", "application/json");
        EXPECT(r_conflict && r_conflict->status == 409 &&
               r_conflict->get_header_value("X-Tona-Error-Code") == "coding_active");
        const json body = json::parse(r_conflict->body);
        EXPECT(body["api_version"] == "1" && body["error"] == "coding_active");
    }
    // Switch to ornith-1.5, yield, and test DELETE guard
    const json sw =
        expect_status(cli.Post("/tona/v1/models/switch", R"({"model":"ornith-1.5"})", "application/json"), 200);
    EXPECT(sw["api_version"] == "1" && sw["model"] == "ornith-1.5" && sw["status"] == "switched");
    const json yd = expect_status(cli.Post("/tona/v1/scheduler/yield", "", "application/json"), 200);
    EXPECT(yd["api_version"] == "1" && yd["status"] == "yielded");
    EXPECT(expect_status(cli.Delete("/tona/v1/models/ornith-1.5"), 403)["error"] == "admin_confirmation_required");
    const httplib::Headers confirm = {{"X-Tona-Admin-Confirm", "1"}};
    (void)expect_status(cli.Delete("/tona/v1/models/no-such-model", confirm), 404);
    EXPECT(expect_status(cli.Delete("/tona/v1/models/ornith-1.5", confirm), 200)["status"] == "removed");
    EXPECT(unloads_b == 1 && srv.ctx.pool.size() == 1);
    EXPECT(expect_status(cli.Delete("/tona/v1/models/inkling-2-mini", confirm), 409)["error"] ==
           "cannot_remove_last_model");

    // Unload, load, and refresh via /tona/v1/models/*
    EXPECT(expect_status(cli.Post("/tona/v1/models/unload", "", "application/json"), 200)["api_version"] == "1");
    const json ld = expect_status(cli.Post("/tona/v1/models/load", "", "application/json"), 200);
    EXPECT(ld["api_version"] == "1" && ld["status"] == "loaded");
    const json ref_off = expect_status(cli.Post("/tona/v1/models/refresh", "", "application/json"), 501);
    EXPECT(ref_off["api_version"] == "1");
    srv.ctx.refresh_models = [&] {
        ModelSlot& added = srv.ctx.pool.add("custom-kb-model");
        srv.ctx.pool.set_slot_task(added, "knowledge");
        return size_t(1);
    };
    const json ref_on = expect_status(cli.Post("/tona/v1/models/refresh", "", "application/json"), 200);
    EXPECT(ref_on["api_version"] == "1" && ref_on["status"] == "ok" && ref_on["added"] == 1 && ref_on["total"] == 2);
    const json ml = expect_status(cli.Get("/tona/v1/models"), 200);
    EXPECT(ml["models"].size() == 2 && ml["models"][1]["task"] == "knowledge");
}

void test_jobs_http_routes() {
    TestServer srv;
    srv.ctx.ready = true;
    srv.start();
    httplib::Client cli("127.0.0.1", srv.port);

    (void)expect_status(cli.Post("/tona/v1/jobs", "{not-json", "application/json"), 400);
    (void)expect_status(cli.Post("/tona/v1/jobs", R"({"kind":"bogus"})", "application/json"), 400);

    const json created =
        expect_status(cli.Post("/tona/v1/jobs", R"({"kind":"transcription","label":"Call.wav","message":"queued"})",
                               "application/json"),
                      201);
    const std::string jid = created["job"]["id"].get<std::string>();
    EXPECT(created["api_version"] == "1");
    EXPECT(created["job"]["status"] == "queued");

    srv.ctx.jobs.update_progress(jid, 0.4, "chunk 2/5");
    const json got = expect_status(cli.Get("/tona/v1/jobs/" + jid), 200);
    EXPECT(got["job"]["status"] == "running");
    EXPECT(got["job"]["progress"] == 0.4);
    EXPECT(expect_status(cli.Get("/tona/v1/status"), 200)["jobs_active"] == 1);

    const json lst = expect_status(cli.Get("/tona/v1/jobs?kind=transcription&status=running"), 200);
    EXPECT(lst["active"] == 1);
    EXPECT(lst["jobs"].size() == 1);

    const json cancelled = expect_status(cli.Delete("/tona/v1/jobs/" + jid), 200);
    EXPECT(cancelled["cancelled"] == true);
    EXPECT(cancelled["job"]["status"] == "cancelled");
    EXPECT(expect_status(cli.Delete("/tona/v1/jobs/" + jid), 200)["cancelled"] == false);

    (void)expect_status(cli.Get("/tona/v1/jobs/job-9999"), 404);
    (void)expect_status(cli.Delete("/tona/v1/jobs/job-9999"), 404);
    (void)expect_status(cli.Post("/tona/v1/jobs", json({{"label", std::string(300, 'x')}}).dump(), "application/json"),
                        400);
    (void)expect_status(
        cli.Post("/tona/v1/jobs", json({{"message", std::string(5000, 'y')}}).dump(), "application/json"), 400);
    for (size_t i = 0; i < JobStore::kDefaultMaxActive; ++i) EXPECT(!srv.ctx.jobs.create("custom", "fill").empty());
    (void)expect_status(cli.Post("/tona/v1/jobs", R"({"kind":"custom"})", "application/json"), 429);
}

std::vector<Message> make_two_section_history() {
    std::vector<Message> msgs;
    msgs.push_back({"system", "You are a coding assistant.", {}, {}, {}});
    for (int i = 0; i < 6; i++) {
        msgs.push_back(
            {"user", "Turn " + std::to_string(i) + ": update engine/server/tona_v1/routes_v1.cpp.", {}, {}, {}});
        msgs.push_back({"assistant", "Applied update " + std::to_string(i) + " cleanly.", {}, {}, {}});
    }
    return msgs;
}

void check_ledger_entry_shape(const json& e) {
    for (const char* k : {"id", "kind", "anchor", "text", "status", "valid_from", "valid_until", "superseded_by",
                          "files", "section", "pinned"})
        EXPECT(e.contains(k));
}

bool entry_mentions_routes_v1(const json& e) {
    if (!e.is_object() || !e.contains("files") || !e["files"].is_array()) return false;
    for (const auto& f : e["files"]) {
        if (f.is_string() && f == "engine/server/tona_v1/routes_v1.cpp") return true;
    }
    return false;
}

void verify_live_ledger_entries(const json& entries) {
    bool saw_superseded = false, saw_active_replacement = false, saw_resolved = false, saw_file = false;
    for (const auto& e : entries) {
        check_ledger_entry_shape(e);
        if (e["status"] == "superseded" && e["superseded_by"].is_string()) saw_superseded = true;
        if (e["status"] == "active" && e["kind"] == "decision" && e["valid_until"].is_null())
            saw_active_replacement = true;
        if (e["status"] == "resolved" && e["kind"] == "open_task") saw_resolved = true;
        if (entry_mentions_routes_v1(e)) saw_file = true;
    }
    EXPECT(saw_superseded);
    EXPECT(saw_active_replacement);
    EXPECT(saw_resolved);
    EXPECT(saw_file);
}

void test_context_ledger_disabled() {
    TestServer srv;
    srv.ctx.ready = true;
    srv.start();
    httplib::Client cli("127.0.0.1", srv.port);
    auto r = cli.Get("/tona/v1/context/ledger");
    EXPECT(r && r->status == 200);
    const json body = json::parse(r->body);
    EXPECT(body["api_version"] == "1" && body["lookback_enabled"] == false && body["sessions"].empty());
    (void)expect_status(cli.Post("/tona/v1/context/ledger/item", R"({"session":"deadbeef","id":"D1","action":"pin"})",
                                 "application/json"),
                        409);
}

void check_ledger_mutation_routes(httplib::Client& cli, const std::string& sid, const std::string& eid) {
    const auto post = [&](const json& payload) {
        return cli.Post("/tona/v1/context/ledger/item", payload.dump(), "application/json");
    };
    const json pinned = expect_status(post({{"session", sid}, {"id", eid}, {"action", "pin"}}), 200);
    EXPECT(pinned["entry"]["pinned"] == true);
    EXPECT(expect_status(post({{"session", sid}, {"id", eid}, {"action", "unpin"}}), 200)["entry"]["pinned"] == false);
    const json forgot = expect_status(post({{"session", sid}, {"id", eid}, {"action", "forget"}}), 200);
    EXPECT(forgot["entry"]["status"] == "resolved" && forgot["entry"]["pinned"] == false);
    (void)expect_status(post({{"session", sid}, {"id", eid}, {"action", "pin"}}), 409);
    (void)expect_status(post({{"session", sid}, {"id", eid}, {"action", "bogus"}}), 400);
    (void)expect_status(cli.Post("/tona/v1/context/ledger/item", "{bad", "application/json"), 400);
    (void)expect_status(post({{"session", "deadbeef00000000"}, {"id", eid}, {"action", "pin"}}), 404);
    (void)expect_status(post({{"session", sid}, {"id", "MISSING"}, {"action", "pin"}}), 404);
}

void test_context_ledger_active_and_persisted() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path tmp = fs::temp_directory_path() / ("tona_v1_ledger_test_" + std::to_string(nonce));
    std::error_code ec;
    fs::remove_all(tmp, ec);

    {
        TestServer srv;
        srv.ctx.ready = true;
        ContextSettings cs;
        cs.mode = LookbackMode::On;
        cs.step_tokens = 20;
        cs.summaries = false;
        cs.persist = true;
        cs.cache_dir = tmp.string();
        srv.ctx.context = std::make_unique<ContextHook>(srv.ctx, cs);

        const auto count = [](const std::string& t) { return (t.size() + 3) / 4; };
        const auto snap = srv.ctx.context->store().observe(make_two_section_history(), count);
        EXPECT(snap.sections.size() >= 2 && snap.sections[0].closed && snap.sections[1].closed);

        const std::string diff1 =
            R"({"add":[)"
            R"({"kind":"decision","subject":"auth_header","text":"Require X-Tona-Admin-Confirm in engine/server/tona_v1/routes_v1.cpp","anchors":["engine/server/tona_v1/routes_v1.cpp","X-Tona-Admin-Confirm"]},)"
            R"({"kind":"open_task","subject":"ledger_test","text":"Update routes_v1.cpp ledger tests","anchors":["engine/server/tona_v1/routes_v1.cpp"]})"
            R"(],"supersede":[],"resolve":[],"section_summary":"Added API guard"})";
        EXPECT(srv.ctx.context->store().store_summary(snap.id, snap.sections[0].key, {"s1", 10, true, "server", ""},
                                                      diff1));

        const std::string diff2 =
            R"({"add":[],"supersede":[{"id":"D1","new_text":"Enforce X-Tona-Admin-Confirm: 1 for DELETE in engine/server/tona_v1/routes_v1.cpp","subject":"auth_header","anchors":["engine/server/tona_v1/routes_v1.cpp","X-Tona-Admin-Confirm: 1"],"reason":"Tightened confirmation check"}],)"
            R"("resolve":[{"id":"T1","note":"Implemented tests"}],"section_summary":"Updated guard"})";
        EXPECT(srv.ctx.context->store().store_summary(snap.id, snap.sections[1].key, {"s2", 10, true, "server", ""},
                                                      diff2));

        tona::context::Ledger disk_ledger;
        (void)disk_ledger.add_or_update({tona::context::LedgerKind::Rule,
                                         "port_rule",
                                         "Bind loopback 127.0.0.1 only",
                                         {"routes_status.cpp"},
                                         "net",
                                         1,
                                         true,
                                         false});
        EXPECT(srv.ctx.context->store().persist_store()->save(0xdeadbeef12345678ULL, {}, disk_ledger));

        srv.start();
        httplib::Client cli("127.0.0.1", srv.port);

        auto r_live = cli.Get("/tona/v1/context/ledger");
        EXPECT(r_live && r_live->status == 200);
        const json live = json::parse(r_live->body);
        EXPECT(live["api_version"] == "1" && live["lookback_enabled"] == true && live["sessions"].size() == 1);
        verify_live_ledger_entries(live["sessions"][0]["entries"]);

        auto r_act = cli.Get("/tona/v1/context/ledger?status=active");
        EXPECT(r_act && r_act->status == 200);
        const json act = json::parse(r_act->body);
        EXPECT(act["sessions"].is_array() && !act["sessions"].empty());
        const json& act_entries = act["sessions"][0]["entries"];
        EXPECT(act_entries.is_array() && !act_entries.empty());
        for (const auto& e : act_entries) EXPECT(e.is_object() && e["status"] == "active");

        auto r_all = cli.Get("/tona/v1/context/ledger?include_persisted=1");
        EXPECT(r_all && r_all->status == 200);
        const json all_doc = json::parse(r_all->body);
        EXPECT(all_doc["sessions"].size() == 2);
        bool saw_persisted = false;
        for (const auto& s : all_doc["sessions"]) {
            if (s["session_id"] == "deadbeef12345678" && s["persisted"] == true) saw_persisted = true;
        }
        EXPECT(saw_persisted);
        check_ledger_mutation_routes(cli, live["sessions"][0]["session_id"].get<std::string>(), "D2");
    }

    fs::remove_all(tmp, ec);
}

}  // namespace

namespace tona::server {
void test_context_ledger_tenant_isolation();
void test_memory_routes_http();
void test_job_cancel_when_finished_full();
}  // namespace tona::server

int main() {
    try {
        test_job_store_lifecycle_and_bounds();
        test_status_capabilities_and_auth();
        test_capabilities_embeddings_only();
        test_control_and_admin_confirm_guard();
        test_jobs_http_routes();
        test_context_ledger_disabled();
        test_context_ledger_active_and_persisted();
        tona::server::test_context_ledger_tenant_isolation();
        tona::server::test_memory_routes_http();
        tona::server::test_job_cancel_when_finished_full();
        if (g_fails > 0) return fprintf(stderr, "%d tona_v1 test assertion(s) failed\n", g_fails), 1;
        printf("tona_v1 tests passed\n");
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "Unhandled exception: %s\n", e.what());
        return 1;
    } catch (...) {
        fprintf(stderr, "Unhandled unknown exception\n");
        return 1;
    }
}
