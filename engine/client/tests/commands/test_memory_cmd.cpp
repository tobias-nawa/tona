// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona memory` against a stand-in server: the request each action sends, what it prints, and the exit code when the
// server refuses or does not answer.
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "base/io/httplib_include.h"
#include "base/project_key.h"
#include "client/agents/agent.h"
#include "client/agents/agent_project.h"
#include "client/tests/client_testkit.h"
#include "client/tests/commands_rig.h"
#include "testing/free_port.h"

using namespace tona::client;
using namespace tona::test;
using nlohmann::json;

namespace {

constexpr const char* kBase = "/tona/v1/memory/";

// Answers every request with `status` and `body` and keeps the last one
class MemoryServer {
public:
    std::string method, path, sent;
    int requests = 0;
    int status = 200;
    std::string body = "{}";

    MemoryServer() {
        const auto h = [this](const httplib::Request& req, httplib::Response& res) {
            method = req.method, path = req.path, sent = req.body, requests++;
            res.status = status;
            res.set_content(body, "application/json");
        };
        svr_.Get(".*", h).Put(".*", h).Post(".*", h).Patch(".*", h).Delete(".*", h);
        port = svr_.bind_to_any_port("127.0.0.1");
        thread_ = std::thread([this] { svr_.listen_after_bind(); });
        svr_.wait_until_ready();
    }
    ~MemoryServer() {
        svr_.stop();
        if (thread_.joinable()) thread_.join();
    }
    MemoryServer(const MemoryServer&) = delete;
    MemoryServer& operator=(const MemoryServer&) = delete;
    int port = 0;

private:
    httplib::Server svr_;
    std::thread thread_;
};

struct MemoryRig {
    MemoryServer server;
    Rig rig{"cmd-memory"};
    tona::base::ProjectId project = tona::base::project_identity(std::filesystem::current_path());

    MemoryRig() { rig.env.port = server.port; }
    int run(std::vector<std::string> args) {
        args.insert(args.begin(), "memory");
        server.method.clear(), server.path.clear(), server.sent.clear();
        return rig.run(args);
    }
    bool asked(const std::string& method, const std::string& suffix) const {
        return server.method == method && server.path == kBase + suffix;
    }
    bool said(const std::string& text) const { return has(rig.out.str(), text); }
};

void test_list_shows_the_active_entries() {
    MemoryRig m;
    m.server.body = R"({"name": "demo", "path": "/src/demo", "enabled": true, "entries": [
        {"id": "a1", "kind": "rule", "strength": "sure", "date": "2026-01-02", "text": "Tests first", "status": "active"},
        {"id": "b2", "kind": "fact", "strength": "likely", "date": "2026-01-03", "text": "Old", "status": "replaced"}]})";
    EXPECT(m.run({}) == kExitOk && m.asked("GET", m.project.key));  // no action: the list
    EXPECT(m.said("demo  /src/demo\nmemory: on\n") && m.said("a1\trule\tsure\t2026-01-02\tTests first\n"));
    EXPECT(!m.said("Old") && !m.said("Lookback is off") && m.said("tona app"));
    EXPECT(m.run({"list", "--json"}) == kExitOk);
    EXPECT(json::parse(m.rig.out.str())["entries"].size() == 2);  // the answer as it came, nothing after it
    m.server.body = R"({"name": "demo", "enabled": false, "lookback_enabled": false})";
    EXPECT(m.run({"list"}) == kExitOk && m.said("memory: off") && m.said("Lookback is off"));
}

void test_on_and_off() {
    MemoryRig m;
    EXPECT(m.run({"on"}) == kExitOk && m.asked("PUT", m.project.key) && m.said("project memory on for this project"));
    const json one = json::parse(m.server.sent);
    EXPECT(one["enabled"] == true && one["name"] == m.project.name && one["path"] == m.project.path);
    EXPECT(m.run({"off"}) == kExitOk && m.asked("PUT", m.project.key) && m.said("project memory off for this project"));
    EXPECT(json::parse(m.server.sent)["enabled"] == false);
    EXPECT(m.run({"off", "--all"}) == kExitOk && m.asked("PUT", "default") && m.said("off for every project"));
    EXPECT(json::parse(m.server.sent) == json({{"enabled", false}}));
    EXPECT(m.run({"on", "--json"}) == kExitOk && json::parse(m.rig.out.str()).is_object());
}

void test_fill_project_tracks_memory_state() {
    MemoryRig m;
    AgentContext c;
    m.server.body = R"({"enabled": true})";
    fill_project(c, m.server.port, "", std::filesystem::current_path().string());
    EXPECT(c.project_memory && hint_text(m.server.port, c.project_memory).contains("[tona:no-memory]"));
    m.server.body = R"({"enabled": false})";
    fill_project(c, m.server.port, "", std::filesystem::current_path().string());
    EXPECT(!c.project_memory && !hint_text(m.server.port, c.project_memory).contains("[tona:no-memory]"));
}

void test_changes_of_entries() {
    MemoryRig m;
    m.server.body = R"({"id": "c3"})";
    EXPECT(m.run({"add", "rule", "Tests", "first"}) == kExitOk && m.asked("POST", m.project.key + "/entries"));
    EXPECT(json::parse(m.server.sent) == json({{"kind", "rule"}, {"text", "Tests first"}}) && m.said("saved as c3"));
    EXPECT(m.run({"sure", "c3"}) == kExitOk && m.asked("PATCH", m.project.key + "/entries/c3"));
    EXPECT(json::parse(m.server.sent) == json({{"strength", "sure"}}) && m.said("kept as sure: c3"));
    EXPECT(m.run({"delete", "c3"}) == kExitOk && m.asked("DELETE", m.project.key + "/entries/c3"));
    EXPECT(m.said("deleted c3"));
    EXPECT(m.run({"delete", "--project"}) == kExitOk && m.asked("DELETE", m.project.key));
    EXPECT(m.said("removed the memory of this project"));
    const std::string old_folder = m.rig.dir.path().string();
    EXPECT(m.run({"adopt", old_folder}) == kExitOk && m.asked("POST", m.project.key + "/adopt"));
    EXPECT(json::parse(m.server.sent)["from"] == tona::base::project_identity(old_folder).key);
}

// A wrong call ends before anything is sent
void test_usage_errors_send_nothing() {
    MemoryRig m;
    const std::vector<std::vector<std::string>> wrong = {
        {"add", "rule"}, {"delete"}, {"delete", "a", "b"}, {"sure"}, {"adopt"}, {"list", "--all"}, {"forget"}};
    for (const auto& args : wrong) EXPECT(m.run(args) == kExitUsage && !m.rig.err.str().empty());
    EXPECT(m.server.requests == 0);
}

void test_refused_and_not_running() {
    MemoryRig m;
    m.server.status = 409, m.server.body = R"({"reason": "secret"})";
    const std::vector<std::vector<std::string>> calls = {
        {"list"}, {"on"}, {"add", "fact", "x"}, {"delete", "a"}, {"delete", "--project"}, {"adopt", "."}};
    for (const auto& args : calls) EXPECT(m.run(args) == kExitFailed && has(m.rig.err.str(), "HTTP 409, secret"));
    m.server.body = R"({"error": "no such entry"})";
    EXPECT(m.run({"sure", "a"}) == kExitFailed && has(m.rig.err.str(), "no such entry"));
    m.server.body = "not json";
    EXPECT(m.run({"list"}) == kExitFailed && has(m.rig.err.str(), "refused (HTTP 409)"));
    m.rig.env.port = free_port();
    EXPECT(m.run({"list"}) == kExitServerDown && has(m.rig.err.str(), "does not answer") && m.rig.out.str().empty());
}

}  // namespace

int main() {
    return run("memory_cmd", [] {
        test_list_shows_the_active_entries();
        test_on_and_off();
        test_fill_project_tracks_memory_state();
        test_changes_of_entries();
        test_usage_errors_send_nothing();
        test_refused_and_not_running();
    });
}
