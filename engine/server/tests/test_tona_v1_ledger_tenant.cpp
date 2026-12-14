// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Regression tests for HTTP tenant scoping on GET /tona/v1/context/ledger and POST /tona/v1/context/ledger/item
// (#1024): same-tenant and single-user app clients work, while cross-tenant clients sharing --api-key cannot read or
// mutate another tenant's live or persisted ledger entries.
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "context/persist.h"
#include "server/server_context.h"
#include "server/tona_v1/routes_v1.h"

namespace fs = std::filesystem;

namespace tona::server {

namespace {

void require_true(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL test_tona_v1_ledger_tenant.cpp:%d: %s\n", line, expr);
        throw std::runtime_error(expr);
    }
}

#define CHECK_V1(x) require_true(static_cast<bool>(x), #x, __LINE__)

struct LedgerTestServer {
    ServerContext ctx;
    int port = 0;
    std::thread th;

    void start() {
        register_gate(ctx);
        register_status_routes(ctx);
        register_tona_v1_routes(ctx);
        port = ctx.svr.bind_to_any_port("127.0.0.1");
        CHECK_V1(port > 0);
        ctx.opt.port = port;
        th = std::thread([this] { ctx.svr.listen_after_bind(); });
        for (int i = 0; i < 100 && !ctx.svr.is_running(); i++)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    ~LedgerTestServer() {
        ctx.context.reset();
        ctx.scheduler.shutdown();
        ctx.svr.stop();
        if (th.joinable()) th.join();
        ctx.pool.shutdown_all();
    }
};

json expect_http(const httplib::Result& r, int status) {
    CHECK_V1(r != nullptr);
    CHECK_V1(r->status == status);
    return json::parse(r->body, nullptr, false);
}

std::string hex_fp(uint64_t fp) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << fp;
    return oss.str();
}

std::vector<Message> make_history(const std::string& tag) {
    return {
        {"system", "You are a coding assistant.", {}, {}, {}},
        {"user", "Rule: keep " + tag + " strictly private.", {}, {}, {}},
        {"assistant", "Decision: store " + tag + " only in " + tag + ".cfg.", {}, {}, {}},
        {"user", "Continue with " + tag + ".", {}, {}, {}},
    };
}

uint64_t tenant_for_key(const std::string& api_key, std::string_view user) {
    httplib::Request req;
    if (!api_key.empty()) req.set_header("x-api-key", api_key);
    return tenant_hash_for_request(req, user);
}

void seed_persisted(context::PersistStore& persist, uint64_t fp, uint64_t tenant, const std::string& tag) {
    context::Ledger l;
    (void)l.add_or_update(
        {context::LedgerKind::Rule, tag + "_rule", "Keep " + tag + " scoped", {tag + ".cfg"}, "sec", 1, true, false});
    CHECK_V1(persist.save(fp, {}, l, 0, tenant));
}

void verify_cross_tenant_mutation_blocked(httplib::Client& cli, const httplib::Headers& auth_hdr,
                                          const std::string& target_session, const std::string& item_id,
                                          const std::string& attacker_user) {
    for (const char* act : {"pin", "unpin", "forget"}) {
        json body = {{"session", target_session}, {"id", item_id}, {"action", act}};
        if (!attacker_user.empty()) body["user"] = attacker_user;
        const json err =
            expect_http(cli.Post("/tona/v1/context/ledger/item", auth_hdr, body.dump(), "application/json"), 404);
        CHECK_V1(err["error"] == "session_not_found");
    }
}

void verify_tenant_sees_only_own(httplib::Client& cli, const httplib::Headers& auth_hdr, const std::string& query,
                                 const std::string& expected_tag, const std::string& forbidden_tag,
                                 size_t expected_sessions) {
    const json doc = expect_http(cli.Get(query, auth_hdr), 200);
    CHECK_V1(doc["lookback_enabled"] == true && doc["sessions"].size() == expected_sessions);
    const std::string dumped = doc.dump();
    CHECK_V1(dumped.contains(expected_tag));
    CHECK_V1(!dumped.contains(forbidden_tag));
}

void verify_tenant_mutations_succeed(httplib::Client& cli, const httplib::Headers& auth_hdr, const std::string& sid,
                                     const std::string& eid, const std::string& user) {
    const auto post = [&](const char* act) {
        json body = {{"session", sid}, {"id", eid}, {"action", act}};
        if (!user.empty()) body["user"] = user;
        return expect_http(cli.Post("/tona/v1/context/ledger/item", auth_hdr, body.dump(), "application/json"), 200);
    };
    CHECK_V1(post("pin")["entry"]["pinned"] == true);
    CHECK_V1(post("unpin")["entry"]["pinned"] == false);
    CHECK_V1(post("forget")["entry"]["status"] == "resolved");
}

struct SeededTenants {
    std::string a_live_sid;
    std::string a_live_num;
    std::string a_live_id;
    std::string a_disk_sid;
    std::string app_live_sid;
    std::string app_live_id;
};

SeededTenants seed_multi_tenant_store(ContextHook& hook, const std::string& api_key) {
    const uint64_t tenant_app = tenant_for_key(api_key, "");
    const uint64_t tenant_a = tenant_for_key(api_key, "alice");
    const uint64_t tenant_b = tenant_for_key(api_key, "bob");
    CHECK_V1(tenant_app != 0 && tenant_a != tenant_app && tenant_b != tenant_a && tenant_b != tenant_app);

    const auto count = [](const std::string& t) { return (t.size() + 3) / 4; };
    const auto snap_app = hook.store().observe(make_history("app_own"), count, {tenant_app, "app-1"});
    const auto snap_a = hook.store().observe(make_history("alice_secret"), count, {tenant_a, "a-1"});
    (void)hook.store().observe(make_history("bob_work"), count, {tenant_b, "b-1"});
    CHECK_V1(snap_app.id != snap_a.id);

    auto persist = hook.store().persist_store();
    CHECK_V1(persist != nullptr && persist->active());
    constexpr uint64_t kAppDiskFp = 0xaaaa000000000001ULL;
    constexpr uint64_t kAliceDiskFp = 0xa11ce00000000001ULL;
    seed_persisted(*persist, kAppDiskFp, tenant_app, "app_disk");
    seed_persisted(*persist, kAliceDiskFp, tenant_a, "alice_disk");

    const auto a_sessions = hook.store().ledger_sessions(tenant_a);
    const auto app_sessions = hook.store().ledger_sessions(tenant_app);
    CHECK_V1(a_sessions.size() == 1 && !a_sessions[0].ledger.items().empty());
    CHECK_V1(app_sessions.size() == 1 && !app_sessions[0].ledger.items().empty());
    return {hex_fp(a_sessions[0].fingerprint),       "session-" + std::to_string(snap_a.id),
            a_sessions[0].ledger.items().front().id, hex_fp(kAliceDiskFp),
            hex_fp(app_sessions[0].fingerprint),     app_sessions[0].ledger.items().front().id};
}

}  // namespace

void test_context_ledger_tenant_isolation() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path tmp = fs::temp_directory_path() / ("tona_v1_ledger_tenant_" + std::to_string(nonce));
    std::error_code ec;
    fs::remove_all(tmp, ec);

    {
        LedgerTestServer srv;
        const std::string api_key(24, 's');
        srv.ctx.opt.api_key = api_key;
        srv.ctx.ready = true;

        ContextSettings cs;
        cs.mode = LookbackMode::On;
        cs.step_tokens = 20;
        cs.summaries = false;
        cs.persist = true;
        cs.cache_dir = tmp.string();
        srv.ctx.context = std::make_unique<ContextHook>(srv.ctx, cs);

        const SeededTenants ids = seed_multi_tenant_store(*srv.ctx.context, api_key);
        srv.start();
        httplib::Client cli("127.0.0.1", srv.port);
        const httplib::Headers hdr_key = {{"x-api-key", api_key}};
        const httplib::Headers hdr_bearer = {{"Authorization", "Bearer " + api_key}};

        // 1. Default app caller (api_key, empty user) sees only app's live + persisted sessions, never alice/bob.
        verify_tenant_sees_only_own(cli, hdr_key, "/tona/v1/context/ledger?include_persisted=1", "app_own",
                                    "alice_secret", 2);
        verify_cross_tenant_mutation_blocked(cli, hdr_key, ids.a_live_sid, ids.a_live_id, "");
        verify_cross_tenant_mutation_blocked(cli, hdr_key, ids.a_disk_sid, "R1", "");
        verify_tenant_mutations_succeed(cli, hdr_key, ids.app_live_sid, ids.app_live_id, "");

        // 2. Tenant B (same --api-key, user=bob) cannot see or mutate Tenant A's live or persisted ledger entries.
        verify_tenant_sees_only_own(cli, hdr_key, "/tona/v1/context/ledger?include_persisted=1&user=bob", "bob_work",
                                    "alice", 1);
        verify_cross_tenant_mutation_blocked(cli, hdr_key, ids.a_live_sid, ids.a_live_id, "bob");
        verify_cross_tenant_mutation_blocked(cli, hdr_key, ids.a_live_num, ids.a_live_id, "bob");
        verify_cross_tenant_mutation_blocked(cli, hdr_key, ids.a_disk_sid, "R1", "bob");

        // 3. Tenant A (Bearer auth, user=alice) sees both live and persisted entries and can pin/unpin/forget them.
        verify_tenant_sees_only_own(cli, hdr_bearer, "/tona/v1/context/ledger?include_persisted=1&user=alice",
                                    "alice_secret", "bob_work", 2);
        verify_tenant_mutations_succeed(cli, hdr_bearer, ids.a_live_sid, ids.a_live_id, "alice");
        verify_tenant_mutations_succeed(cli, hdr_bearer, ids.a_disk_sid, "R1", "alice");
    }

    fs::remove_all(tmp, ec);
}

void test_job_cancel_when_finished_full() {
    // 1. Direct JobStore(64): start job-1, finish 64 newer jobs (job-2..job-65), then cancel job-1.
    JobStore store(64);
    const std::string job1 = store.create("transcription", "LongCall.wav", "queued");
    CHECK_V1(store.start(job1, "running"));
    std::string first_finished;
    for (int i = 0; i < 64; ++i) {
        const std::string jid = store.create("custom", "done-" + std::to_string(i));
        if (i == 0) first_finished = jid;
        CHECK_V1(!jid.empty() && store.complete(jid, json::object(), "ok"));
    }
    BgJobSnapshot snap;
    CHECK_V1(store.cancel(job1, &snap) == CancelJobResult::Cancelled);
    CHECK_V1(snap.id == job1 && snap.status == BgJobStatus::Cancelled && snap.cancel_requested);
    CHECK_V1(store.get(job1).has_value() && !store.get(first_finished).has_value());
    BgJobSnapshot already;
    CHECK_V1(store.cancel(job1, &already) == CancelJobResult::AlreadyFinished && already.id == job1);

    // 2. HTTP DELETE /tona/v1/jobs/<id> must return 200 with the cancelled snapshot even when finished history is full.
    LedgerTestServer srv;
    srv.ctx.ready = true;
    srv.start();
    httplib::Client cli("127.0.0.1", srv.port);
    const json created = expect_http(
        cli.Post("/tona/v1/jobs", R"({"kind":"transcription","label":"OldActive.wav"})", "application/json"), 201);
    const std::string old_id = created["job"]["id"].get<std::string>();
    CHECK_V1(srv.ctx.jobs.start(old_id, "running"));
    for (size_t i = 0; i < JobStore::kDefaultMaxFinished; ++i) {
        const std::string jid = srv.ctx.jobs.create("custom", "newer-" + std::to_string(i));
        CHECK_V1(!jid.empty() && srv.ctx.jobs.complete(jid, json::object()));
    }
    const json cancelled = expect_http(cli.Delete("/tona/v1/jobs/" + old_id), 200);
    CHECK_V1(cancelled["api_version"] == "1" && cancelled["cancelled"] == true);
    CHECK_V1(cancelled["job"]["id"] == old_id && cancelled["job"]["status"] == "cancelled");
    const json fetched = expect_http(cli.Get("/tona/v1/jobs/" + old_id), 200);
    CHECK_V1(fetched["job"]["id"] == old_id && fetched["job"]["status"] == "cancelled");
}

}  // namespace tona::server
