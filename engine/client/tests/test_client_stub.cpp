// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The feed against a stub HTTP server with a recorded-shape /status: the poller thread of tona, the typed view and
// the Start page, and what the screen shows when the server goes away. Each stub binds an ephemeral loopback port; the
// server on 8662 is never touched.
#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>

#include "base/io/httplib_include.h"
#include "client/agents/agent_server.h"
#include "client/commands/commands.h"
#include "client/feed.h"
#include "client/tests/client_testkit.h"
#include "client/views/screen.h"
#include "client/views/term.h"

using namespace tona::client;
using namespace tona::test;
namespace top = tona::top;

namespace {

std::string g_data;

// Serves the document; each request advances the decode token count of the first running request by 100
class StubServer {
public:
    explicit StubServer(const std::string& file, int port = 0) : doc_(nlohmann::json::parse(read_text(file))) {
        svr_.Get("/status", [this](const httplib::Request&, httplib::Response& res) {
            nlohmann::json d = doc_;
            d["engine"]["active"][0]["out_tokens"] = 480 + 100 * polls_++;
            res.set_content(d.dump(), "application/json");
        });
        if (port > 0) {
            EXPECT(svr_.bind_to_port("127.0.0.1", port));
            port_ = port;
        } else {
            port_ = svr_.bind_to_any_port("127.0.0.1");
            EXPECT(port_ > 0);
        }
        thread_ = std::thread([this] { svr_.listen_after_bind(); });
        svr_.wait_until_ready();
    }
    ~StubServer() { stop(); }
    void stop() {
        svr_.stop();
        if (thread_.joinable()) thread_.join();
    }
    int port() const { return port_; }
    int polls() const { return polls_; }

private:
    nlohmann::json doc_;
    httplib::Server svr_;
    int port_ = 0;
    std::thread thread_;
    std::atomic<int> polls_{0};
};

void test_fetch_and_commands_against_the_stub() {
    StubServer stub(g_data + "/status-decode.json");
    const std::string url = "http://127.0.0.1:" + std::to_string(stub.port());
    const ServerView v = fetch_server_view(url);
    EXPECT(v.up && v.ready && v.conversation_count() == 2);
    stub.stop();
    const ServerView gone = fetch_server_view(url);
    EXPECT(!gone.up && gone.error.empty());  // nothing listens: "not running", no error line
}

void test_poller_feeds_the_start_page() {
    StubServer stub(g_data + "/status-decode.json");
    const int port = stub.port();
    top::Shared sh;
    std::atomic<bool> quit{false}, log{false};
    // A clock that moves exactly 250 ms per poll: the rate is then the stub's 100 tokens per poll and nothing else.
    // With the real clock a slow runner's longer sleeps lowered it below the bound (macOS CI, 2026-11-26)
    std::atomic<int> ticks{0};
    const top::PollerConfig cfg{"http://127.0.0.1:" + std::to_string(port), false, true, &quit, &log, [] {},
                                [&ticks] { return 0.25 * ticks++; }};
    std::thread poller([&] { top::poll_status(sh, cfg); });
    auto up = [&sh] {  // the poller writes it under the lock
        std::lock_guard lk(sh.mu);
        return sh.up;
    };
    for (int i = 0; i < 40 && stub.polls() < 6; i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    UiState ui = test_state("status-decode.json", g_data);
    fill_from_feed(ui, sh);
    EXPECT(ui.server.up && ui.server.conversation_count() == 2);
    // The rate comes from the token counts of consecutive polls: 100 tokens per 250 ms of the test's clock
    double best = 0;
    for (double r : ui.rates) best = std::max(best, r);
    EXPECT(std::abs(best - 400) < 1e-3);
    const std::string page = joined(render(ui));
    EXPECT(has(strip_color(page), "tok/s") && has(strip_color(page), "avg "));
    stub.stop();
    for (int i = 0; i < 30 && up(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    fill_from_feed(ui, sh);
    EXPECT(!ui.server.up && !ui.server.error.empty());  // the screen sees the server go, and why
    {
        // The restart is done and the new server answers: the connection error of the gap is gone, so the page shows
        // the server and never "Load failed: Could not establish connection"
        StubServer again(g_data + "/status-decode.json", port);
        for (int i = 0; i < 30 && !up(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        UiState back = ui;
        fill_from_feed(back, sh);
        EXPECT(back.server.up && back.server.error.empty());
        EXPECT(!has(strip_color(joined(render(back))), "Load failed"));
    }
    for (int i = 0; i < 30 && up(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    quit = true;
    poller.join();
    EXPECT(has(strip_color(joined(render(ui))), "not running"));
}

void test_authenticated_status_clients() {
    const nlohmann::json doc = nlohmann::json::parse(read_text(g_data + "/status-decode.json"));
    httplib::Server svr;
    svr.Get("/status", [&doc](const httplib::Request& req, httplib::Response& res) {
        if (req.get_header_value("Authorization") != "Bearer secret-key") {
            res.status = 401;
            res.set_content(R"({"error":"unauthorized"})", "application/json");
            return;
        }
        res.set_content(doc.dump(), "application/json");
    });
    const int port = svr.bind_to_any_port("127.0.0.1");
    EXPECT(port > 0);
    std::thread http([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();
    const std::string url = "http://127.0.0.1:" + std::to_string(port);

    // fetch_server_view fails without key and succeeds with Bearer token
    const ServerView unauth = fetch_server_view(url);
    EXPECT(!unauth.up && unauth.error == "HTTP 401");
    const ServerView authed = fetch_server_view(url, "secret-key");
    EXPECT(authed.up && authed.ready && authed.conversation_count() == 2);

    // StatusPoller authenticates GET /status when PollerConfig::api_key is set
    top::Shared sh;
    std::atomic<bool> quit{false}, log{false};
    top::PollerConfig cfg{url, false, true, &quit, &log, [] {}};
    cfg.api_key = "secret-key";
    std::thread poller([&] { top::poll_status(sh, cfg); });
    for (int i = 0; i < 40; i++) {
        {
            std::lock_guard lk(sh.mu);
            if (sh.up) break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    quit = true;
    poller.join();
    EXPECT(sh.up && sh.error.empty());

    // agent_server helpers authenticate GET /status with the Bearer key
    EXPECT(!server_answers(port));
    EXPECT(server_answers(port, "secret-key"));
    EXPECT(server_engine_state(port).empty());
    EXPECT(server_engine_state(port, "secret-key") == "prefill");
    std::ostringstream out, err;
    EXPECT(wait_until_ready(port, 2, out, err, "secret-key"));

    svr.stop();
    http.join();
}

void test_poller_catches_invalid_url_scheme() {
    top::Shared sh;
    std::atomic<bool> quit{false}, log{false};
    const top::PollerConfig cfg{"ftp://127.0.0.1:8662", false, true, &quit, &log, [] {}};
    std::thread poller([&] { top::poll_status(sh, cfg); });
    poller.join();
    std::lock_guard lk(sh.mu);
    EXPECT(!sh.up && !sh.error.empty() && has(sh.error, "ftp"));
}

void test_fetch_server_view_rejects_deep_and_oversized_json() {
    std::string body;
    httplib::Server svr;
    svr.Get("/status",
            [&](const httplib::Request&, httplib::Response& res) { res.set_content(body, "application/json"); });
    const int port = svr.bind_to_any_port("127.0.0.1");
    EXPECT(port > 0);
    std::thread http([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();
    const std::string url = "http://127.0.0.1:" + std::to_string(port);

    body = std::string(2000, '[') + std::string(2000, ']');
    const ServerView deep = fetch_server_view(url);
    EXPECT(!deep.up && deep.error == "answer is not JSON");

    body = std::string(R"({"ready":true,"pad":")") + std::string(size_t(2) << 20, 'a') + R"("})";
    const ServerView huge = fetch_server_view(url);
    EXPECT(!huge.up && huge.error == "status response exceeds size limit");

    svr.stop();
    http.join();
}

}  // namespace

int main(int argc, char** argv) {
    return run("client_stub", [argc, argv] {
        g_data = argc > 1 ? argv[1] : ".";  // inside run: the copy may throw, and run reports it
        test_fetch_and_commands_against_the_stub();
        test_poller_feeds_the_start_page();
        test_authenticated_status_clients();
        test_poller_catches_invalid_url_scheme();
        test_fetch_server_view_rejects_deep_and_oversized_json();
    });
}
