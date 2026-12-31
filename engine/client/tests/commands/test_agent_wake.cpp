// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for waking an idle-unloaded server in wait_until_ready(), reporting unloaded state in ServerView /
// `tona status` / TUI, and syncing tona-agent in `tona autostart`.
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

#include "base/io/httplib_include.h"
#include "client/agents/agent_server.h"
#include "client/commands/commands.h"
#include "client/commands/service_cmd.h"
#include "client/tests/client_testkit.h"
#include "client/tests/client_viewkit.h"
#include "client/views/server_view.h"
#include "client/views/ui.h"
#include "client/views/view.h"
#include "core/service/autostart.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;
using nlohmann::json;

namespace {

struct WakeStub {
    httplib::Server svr;
    std::thread th;
    int port = 0;
    std::atomic<int> load_calls{0};
    std::atomic<bool> ready{false};
    std::mutex mu;
    std::string auth_seen;
    int load_status = 200;
    std::string load_body = R"({"status":"loaded"})";
    std::string initial_state = "unloaded";

    explicit WakeStub(std::string state = "unloaded", int post_status = 200,
                      std::string post_body = R"({"status":"loaded"})")
        : load_status(post_status), load_body(std::move(post_body)), initial_state(std::move(state)) {
        svr.Get("/status", [this](const httplib::Request&, httplib::Response& res) {
            if (ready.load()) {
                res.set_content(R"({"ready":true,"state":"loaded","engine":{"state":"idle"}})", "application/json");
                return;
            }
            const json body = {{"ready", false},
                               {"state", initial_state},
                               {"phases", json::array({{{"name", "weights"}, {"done", 100}, {"total", 100}}})}};
            res.set_content(body.dump(), "application/json");
        });
        svr.Post("/tona/v1/models/load", [this](const httplib::Request& req, httplib::Response& res) {
            {
                std::lock_guard<std::mutex> lk(mu);
                auth_seen = req.get_header_value("Authorization");
            }
            load_calls.fetch_add(1);
            res.status = load_status;
            res.set_content(load_body, "application/json");
            if (load_status >= 200 && load_status <= 299) ready.store(true);
        });
        port = svr.bind_to_any_port("127.0.0.1");
        th = std::thread([this] { svr.listen_after_bind(); });
        svr.wait_until_ready();
    }

    ~WakeStub() {
        svr.stop();
        if (th.joinable()) th.join();
    }
    WakeStub(const WakeStub&) = delete;
    WakeStub& operator=(const WakeStub&) = delete;

    std::string auth() {
        std::lock_guard<std::mutex> lk(mu);
        return auth_seen;
    }
};

void test_wait_until_ready_wakes_unloaded_server() {
    WakeStub stub("unloaded", 200, R"({"status":"loaded"})");
    std::ostringstream out, err;
    EXPECT(wait_until_ready(stub.port, 5, out, err, "secretkey"));
    EXPECT(stub.load_calls.load() == 1);
    EXPECT(stub.auth() == "Bearer secretkey");
    EXPECT(has(out.str(), "waking model"));
    EXPECT(err.str().empty());
}

void test_wait_until_ready_reports_load_503() {
    WakeStub stub("unloaded", 503, R"({"status":"error","error":"out of memory"})");
    std::ostringstream out, err;
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT(!wait_until_ready(stub.port, 10, out, err, "secretkey"));
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    EXPECT(stub.load_calls.load() == 1);
    EXPECT(has(err.str(), "Error while loading: out of memory"));
    EXPECT(elapsed < std::chrono::seconds(5));
}

void test_wait_until_ready_times_out_on_http_200_not_ready() {
    WakeStub stub("loading", 200, R"({"status":"loaded"})");
    std::ostringstream out, err;
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT(!wait_until_ready(stub.port, 1, out, err, "secretkey"));
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    EXPECT(stub.load_calls.load() == 0);
    EXPECT(has(err.str(), "did not become ready within 1 s"));
    EXPECT(elapsed < std::chrono::seconds(5));
}

void test_wait_until_ready_strips_escapes_from_server_text() {
    const std::string osc = "\x1b]52;c;QQ==\x07";
    {
        WakeStub stub("unloaded", 503, json({{"error", "bad" + osc + "arch"}}).dump());
        std::ostringstream out, err;
        EXPECT(!wait_until_ready(stub.port, 10, out, err, "k"));
        EXPECT(has(err.str(), "Error while loading: badarch"));
        EXPECT(!has(err.str(), "\x1b]52"));
    }
    httplib::Server svr;
    std::atomic<int> n{0};
    svr.Get("/status", [&](const httplib::Request&, httplib::Response& res) {
        json doc = {{"ready", false}, {"state", "loading"}};
        if (n.fetch_add(1) == 0)
            doc["phases"] = json::array({{{"name", "w" + osc + "x"}, {"done", 1}, {"total", 2}}});
        else
            doc["error"] = "boom" + osc + "!";
        res.set_content(doc.dump(), "application/json");
    });
    const int port = svr.bind_to_any_port("127.0.0.1");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();
    std::ostringstream out, err;
    EXPECT(!wait_until_ready(port, 10, out, err, "k"));
    EXPECT(has(out.str(), "loading: wx 50%"));
    EXPECT(has(err.str(), "Error while loading: boom!"));
    EXPECT(!has(out.str(), "\x1b]52") && !has(err.str(), "\x1b]52"));
    svr.stop();
    th.join();
}

json unloaded_status_doc() {
    return {{"ready", false},
            {"state", "unloaded"},
            {"uptime", 420.0},
            {"config", {{"model", "Ornith-1.5-35B-Q4_K_M.gguf"}, {"n_ctx", 65536}}},
            {"phases", json::array({{{"name", "weights"}, {"done", 100}, {"total", 100}, {"t0", 0}, {"t1", 1}}})}};
}

void test_server_view_status_and_tui_unloaded() {
    const ServerView v = parse_status(unloaded_status_doc(), true, "");
    EXPECT(v.up && !v.ready && v.unloaded && v.state == "unloaded");
    EXPECT(!v.loading());
    EXPECT(v.load_fraction() == 0.0);

    TempDir dir("cmd-status-unloaded");
    fs::create_directories(dir.path() / "work");
    const Env env = Env::for_checkout(dir.path().string());
    Services svc;
    svc.status = [] { return parse_status(unloaded_status_doc(), true, ""); };
    svc.catalog = [] { return test_catalog(); };
    svc.offer = [] { return test_offer(); };
    std::ostringstream out, err;
    Io io;
    io.out = &out, io.err = &err;

    EXPECT(run_command({"status"}, env, svc, io) == kExitOk);
    EXPECT(has(out.str(), "Server: idle (model unloaded)"));
    EXPECT(!has(out.str(), "loading") && !has(out.str(), "Loading"));

    out.str(""), err.str("");
    EXPECT(run_command({"status", "--json"}, env, svc, io) == kExitOk);
    const json parsed = json::parse(out.str());
    EXPECT(parsed["server"]["state"] == "unloaded");
    EXPECT(parsed["load_fraction"] == 0.0);

    UiState ui;
    ui.width = 80;
    ui.height = 24;
    ui.server = v;
    ui.catalog = test_catalog();
    ui.offer = test_offer();
    const std::string screen = plain(render(ui));
    EXPECT(has(screen, "idle (unloaded)"));
    EXPECT(!has(screen, "loading"));
}

#ifndef _WIN32
void test_autostart_command_syncs_tona_agent() {
    TempDir dir("autostart-agent-sync");
    const fs::path bin = dir.path() / "fakebin";
    const fs::path log = dir.path() / "calls.log";
    const fs::path root = dir.path() / "root";
    fs::create_directories(bin);
    fs::create_directories(root / "current/bin");
    std::ofstream(root / "current/bin/tona-agent") << "#!/bin/sh\n";

    const fs::path sc = bin / "systemctl";
    std::ofstream(sc) << "#!/bin/sh\necho \"systemctl $*\" >> " << log << "\n"
                      << "if [ \"$2\" = \"-q\" ] && [ \"$3\" = \"is-enabled\" ]; then exit 1; fi\nexit 0\n";
    fs::permissions(sc, fs::perms::owner_all);
    const fs::path lc = bin / "launchctl";
    std::ofstream(lc) << "#!/bin/sh\necho \"launchctl $*\" >> " << log << "\nexit 0\n";
    fs::permissions(lc, fs::perms::owner_all);

    const char* prev_path = std::getenv("PATH");
    const std::string old_path = prev_path ? prev_path : "";
    const char* prev_home = std::getenv("HOME");
    const std::string old_home = prev_home ? prev_home : "";
    set_env("PATH", (bin.string() + ":" + old_path).c_str());
    set_env("HOME", dir.path().string().c_str());

    Env linux_env = Env::for_release(root.string());
    linux_env.macos = false;
    linux_env.no_systemd = false;
    std::ostringstream out, err;
    EXPECT(run_autostart_command(linux_env, "on", out, err) == 0);
    const std::string calls_on = read_text(log.string());
    EXPECT(has(calls_on, "systemctl --user enable tona-server\n"));
    EXPECT(has(calls_on, "systemctl --user enable tona-agent\n"));

    fs::remove(log);
    EXPECT(run_autostart_command(linux_env, "off", out, err) == 0);
    const std::string calls_off = read_text(log.string());
    EXPECT(has(calls_off, "systemctl --user disable tona-server\n"));
    EXPECT(!has(calls_off, "disable tona-agent"));

    Env mac_env = Env::for_release(root.string());
    mac_env.macos = true;
    EXPECT(run_autostart_command(mac_env, "on", out, err) == 0);
    EXPECT(fs::exists(dir.path() / "Library/LaunchAgents/com.tobiasnawa.tona.plist"));
    EXPECT(fs::exists(dir.path() / "Library/LaunchAgents/com.tobiasnawa.tona.agent.plist"));
    EXPECT(run_autostart_command(mac_env, "off", out, err) == 0);
    EXPECT(!fs::exists(dir.path() / "Library/LaunchAgents/com.tobiasnawa.tona.plist"));
    EXPECT(fs::exists(dir.path() / "Library/LaunchAgents/com.tobiasnawa.tona.agent.plist"));

    set_env("PATH", old_path.c_str());
    set_env("HOME", old_home.c_str());
}
#endif

void test_agent_server_handles_wrong_typed_json() {
    httplib::Server svr;
    std::atomic<int> polls{0};
    svr.Get("/v1/models", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(R"({"data":[null,{"id":123},{"id":"m1","display_name":null,"meta":{"n_ctx":"big"},)"
                        R"("vision":{"encoder":"yes"},"active":"true","loaded":1},)"
                        R"({"id":"m2","display_name":"M2","meta":{"n_ctx":32768},"vision":{"encoder":true},)"
                        R"("active":true,"loaded":true}]})",
                        "application/json");
    });
    svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(R"({"n_ctx":"bad"})", "application/json");
    });
    svr.Get("/status", [&polls](const httplib::Request&, httplib::Response& res) {
        const int n = polls.fetch_add(1);
        if (n == 0) {
            res.set_content(
                R"({"ready":false,"engine":{"state":null},"phases":[{"name":null,"done":"x","total":"y"}]})",
                "application/json");
        } else if (n == 1) {
            res.set_content(
                R"({"ready":false,"state":"loading","phases":[{"name":"weights","done":"bad","total":100}]})",
                "application/json");
        } else {
            res.set_content(R"({"ready":true,"state":"loaded","engine":{"state":"idle"}})", "application/json");
        }
    });
    const int port = svr.bind_to_any_port("127.0.0.1");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    const std::vector<AgentModel> models = server_models(port, "k");
    EXPECT(models.size() == 2);
    EXPECT(models[0].id == "m1" && models[0].name == "m1" && models[0].n_ctx == 0 && !models[0].vision &&
           !models[0].active && !models[0].loaded);
    EXPECT(models[1].id == "m2" && models[1].name == "M2" && models[1].n_ctx == 32768 && models[1].vision &&
           models[1].active && models[1].loaded);
    EXPECT(server_context_size(port) == 0);
    EXPECT(server_engine_state(port, "k").empty());

    std::ostringstream out, err;
    EXPECT(wait_until_ready(port, 5, out, err, "k"));
    EXPECT(has(out.str(), "loading: weights 0%"));
    EXPECT(server_engine_state(port, "k") == "idle");

    svr.stop();
    th.join();
}

}  // namespace

int main() {
    return run("agent_wake", [] {
        test_wait_until_ready_wakes_unloaded_server();
        test_wait_until_ready_reports_load_503();
        test_wait_until_ready_times_out_on_http_200_not_ready();
        test_wait_until_ready_strips_escapes_from_server_text();
        test_server_view_status_and_tui_unloaded();
        test_agent_server_handles_wrong_typed_json();
#ifndef _WIN32
        test_autostart_command_syncs_tona_agent();
#endif
    });
}
