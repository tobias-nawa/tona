// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Every project memory route through the real HTTP layer (#1642), with the bodies the app page sends: the gate in front
// of the routes refuses a body on every method but POST, PUT and PATCH of the memory routes, and this walk is what
// shows it. No model is loaded.
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#include "server/server_context.h"
#include "server/tona_v1/routes_v1.h"

namespace fs = std::filesystem;

namespace tona::server {

namespace {

void require_true(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL test_memory_routes_http.cpp:%d: %s\n", line, expr);
        throw std::runtime_error(expr);
    }
}

#define CHECK_M(x) require_true(static_cast<bool>(x), #x, __LINE__)

constexpr const char* kKey = "00000000000000a1";
constexpr const char* kOld = "00000000000000b2";
constexpr const char* kJson = "application/json";

struct MemoryServer {
    ServerContext ctx;
    int port = 0;
    std::thread th;

    void start() {
        register_gate(ctx);
        register_status_routes(ctx);
        register_tona_v1_routes(ctx);
        port = ctx.svr.bind_to_any_port("127.0.0.1");
        CHECK_M(port > 0);
        ctx.opt.port = port;
        th = std::thread([this] { ctx.svr.listen_after_bind(); });
        ctx.svr.wait_until_ready();
    }

    ~MemoryServer() {
        ctx.context.reset();
        ctx.scheduler.shutdown();
        ctx.svr.stop();
        if (th.joinable()) th.join();
        ctx.pool.shutdown_all();
    }
};

json answer(const httplib::Result& r, int status) {
    CHECK_M(r != nullptr);
    if (r->status != status) std::fprintf(stderr, "expected %d, got %d: %s\n", status, r->status, r->body.c_str());
    CHECK_M(r->status == status);
    return r->body.empty() ? json::object() : json::parse(r->body, nullptr, false);
}

std::string entry_id_of(const json& project, const std::string& text_part) {
    for (const auto& e : project["entries"])
        if (e["text"].get<std::string>().contains(text_part)) return e["id"];
    return {};
}

// Whether the project list holds a project with entries or a setting of its own
bool listed(httplib::Client& cli, const httplib::Headers& hdr, const std::string& key) {
    const json list = answer(cli.Get("/tona/v1/memory/projects", hdr), 200);
    for (const auto& p : list["projects"])
        if (p["key"] == key && p["entries"].get<int>() > 0) return true;
    return false;
}

}  // namespace

void test_memory_routes_http() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path tmp = fs::temp_directory_path() / ("tona_memory_http_" + std::to_string(nonce));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    {
        MemoryServer srv;
        srv.ctx.opt.api_key = std::string(24, 'm');
        srv.ctx.ready = true;
        ContextSettings cs;
        cs.mode = LookbackMode::On;
        cs.summaries = false;
        cs.persist = true;
        cs.cache_dir = tmp.string();
        srv.ctx.context = std::make_unique<ContextHook>(srv.ctx, cs);
        srv.start();
        httplib::Client cli("127.0.0.1", srv.port);
        const httplib::Headers hdr = {{"Authorization", "Bearer " + srv.ctx.opt.api_key}};
        const std::string base = "/tona/v1/memory/";
        const std::string proj = base + kKey;
        const std::string gone = "/nonexistent-folder-" + std::to_string(nonce);

        const json listing = answer(cli.Get(base + "projects", hdr), 200);
        CHECK_M(listing["projects"].empty() && listing["lookback_enabled"] == true &&
                listing["default_enabled"] == true);
        // Unknown project reports enabled by default
        CHECK_M(answer(cli.Get(proj, hdr), 200)["enabled"] == true);
        // The switch for every project off, then back on
        CHECK_M(answer(cli.Put(base + "default", hdr, R"({"enabled":false})", kJson), 200)["default_enabled"] == false);
        CHECK_M(answer(cli.Get(proj, hdr), 200)["enabled"] == false);
        CHECK_M(answer(cli.Put(base + "default", hdr, R"({"enabled":true})", kJson), 200)["default_enabled"] == true);
        // One project on, with the name and folder the CLI sends, and an old one whose folder is gone
        const json on =
            answer(cli.Put(proj, hdr, R"({"enabled":true,"name":"shop","path":"/home/me/shop"})", kJson), 200);
        CHECK_M(on["enabled"] == true && on["key"] == kKey);
        answer(cli.Put(base + kOld, hdr, json({{"enabled", true}, {"name", "shop"}, {"path", gone}}).dump(), kJson),
               200);
        // `tona memory off --all` disables existing projects too, and `on --all` brings them back
        CHECK_M(answer(cli.Put(base + "default", hdr, R"({"enabled":false})", kJson), 200)["default_enabled"] == false);
        CHECK_M(answer(cli.Get(proj, hdr), 200)["enabled"] == false);
        CHECK_M(answer(cli.Put(base + "default", hdr, R"({"enabled":true})", kJson), 200)["default_enabled"] == true);
        CHECK_M(answer(cli.Get(proj, hdr), 200)["enabled"] == true);
        // Add, edit, make firm, preview, delete an entry
        const json made =
            answer(cli.Post(proj + "/entries", hdr, R"({"kind":"rule","text":"Always use tabs."})", kJson), 201);
        const std::string id = made["id"];
        CHECK_M(!id.empty());
        answer(cli.Post(base + kOld + "/entries", hdr, R"({"kind":"fact","text":"Staging runs in Frankfurt."})", kJson),
               201);
        const json edited =
            answer(cli.Patch(proj + "/entries/" + id, hdr, R"({"text":"Always use tabs in C files."})", kJson), 200);
        CHECK_M(entry_id_of(edited, "in C files") == id);
        const json firm = answer(cli.Patch(proj + "/entries/" + id, hdr, R"({"strength":"sure"})", kJson), 200);
        CHECK_M(firm["entries"][0]["strength"] == "sure");
        const json preview = answer(cli.Post(proj + "/preview", hdr, R"({"text":"tabs in C files"})", kJson), 200);
        CHECK_M(preview.contains("entries") && preview.contains("tokens"));
        // Adopt moves the entries of the old folder and removes the old project
        const json adopted = answer(cli.Post(proj + "/adopt", hdr, json({{"from", kOld}}).dump(), kJson), 200);
        CHECK_M(!entry_id_of(adopted, "Frankfurt").empty());
        CHECK_M(listed(cli, hdr, kOld) == false);
        // Delete: no body, an entry and then the project
        answer(cli.Delete(proj + "/entries/" + id, hdr), 200);
        CHECK_M(answer(cli.Get(proj, hdr), 200)["entries"].size() == 1);
        CHECK_M(cli.Delete(proj, hdr)->status == 204);
        CHECK_M(answer(cli.Get(proj, hdr), 200)["entries"].empty());
        // A body anywhere else on PUT, PATCH or DELETE stays refused
        answer(cli.Put("/v1/models", hdr, "{}", kJson), 400);
        answer(cli.Patch("/tona/v1/context/ledger", hdr, "{}", kJson), 400);
        answer(cli.Delete(proj + "/entries/M1", hdr, "{}", kJson), 400);
    }
    fs::remove_all(tmp, ec);
}

}  // namespace tona::server
