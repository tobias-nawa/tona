// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A server that accepts connections and answers late is busy, not "not running": three stubs (refused, answers after
// 5 s, never answers) against the status fetch, the agent launcher check and the wait for a busy server.
#include <atomic>
#include <chrono>
#include <sstream>
#include <thread>

#include "base/io/httplib_include.h"
#include "client/agents/agent_server.h"
#include "client/commands/commands.h"
#include "client/tests/client_testkit.h"
#include "update/switch.h"

using namespace tona::client;
using namespace tona::test;

namespace {

using Clock = std::chrono::steady_clock;

// Accepts at once; /status answers after `delay_ms`, or never (until the stub ends) when it is negative
class SlowServer {
public:
    explicit SlowServer(int delay_ms) {
        // The server is "ready" delay_ms after the stub started, whatever the number of earlier requests
        const auto end = Clock::now() + std::chrono::milliseconds(delay_ms < 0 ? 600000 : delay_ms);
        svr_.Get("/status", [this, end](const httplib::Request&, httplib::Response& res) {
            while (!stopping_ && Clock::now() < end) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            res.set_content(R"({"ready": true, "engine": {"state": "idle"}})", "application/json");
        });
        port_ = svr_.bind_to_any_port("127.0.0.1");
        thread_ = std::thread([this] { svr_.listen_after_bind(); });
        svr_.wait_until_ready();
    }
    ~SlowServer() {
        stopping_ = true;
        svr_.stop();
        if (thread_.joinable()) thread_.join();
    }
    SlowServer(const SlowServer&) = delete;
    SlowServer& operator=(const SlowServer&) = delete;
    int port() const { return port_; }
    std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }

private:
    httplib::Server svr_;
    std::thread thread_;
    std::atomic<bool> stopping_{false};
    int port_ = 0;
};

int free_port() {
    httplib::Server probe;
    const int port = probe.bind_to_any_port("127.0.0.1");
    probe.stop();  // the destructor keeps the bound socket open: a port that "nobody listens on" would accept
    return port;
}

double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

void test_nothing_listens_is_not_running() {
    const int port = free_port();
    const auto t0 = Clock::now();
    const ServerView v = fetch_server_view("http://127.0.0.1:" + std::to_string(port));
    EXPECT(!v.up && !v.silent && v.error.empty());
    EXPECT(server_reach(port) == Reach::Absent);
    EXPECT(seconds_since(t0) < 4);
}

void test_a_slow_answer_is_waited_for_and_named() {
    SlowServer slow(5000);
    int said = 0;
    std::string line;
    const ServerView v =
        fetch_server_view_waiting(slow.url(), "", 20, 2, [&](const std::string& s) { said++, line = s; });
    EXPECT(v.up && v.ready && !v.silent);
    EXPECT(said == 1 && line.contains("busy or loading"));
}

void test_a_server_that_never_answers_is_busy_not_down() {
    SlowServer never(-1);
    int said = 0;
    const auto t0 = Clock::now();
    const ServerView v = fetch_server_view_waiting(never.url(), "", 6, 2, [&](const std::string&) { said++; });
    EXPECT(!v.up && v.silent);
    EXPECT(v.error.contains("busy or loading") && !v.error.contains("not running"));
    EXPECT(said == 1);
    EXPECT(seconds_since(t0) >= 4 && seconds_since(t0) < 12);
    EXPECT(server_reach(never.port(), "", 1) == Reach::Silent);
}

void test_the_launcher_waits_for_a_busy_server() {
    SlowServer slow(5000);
    std::ostringstream out;
    EXPECT(server_reach(slow.port(), "", 1) == Reach::Silent);
    EXPECT(wait_while_busy(slow.port(), "", 20, out));
    EXPECT(out.str().contains("busy or loading"));
    SlowServer never(-1);
    std::ostringstream out2;
    EXPECT(!wait_while_busy(never.port(), "", 6, out2));
    EXPECT(!wait_while_busy(free_port(), "", 6, out2));  // nothing listens: no wait
}

void test_ocr_and_transcribe_say_busy_not_start() {
    SlowServer never(-1);
    httplib::Client cli(never.url());
    cli.set_read_timeout(1, 0);
    const auto res = cli.Get("/status");
    const std::string busy = no_answer_text(res, never.url(), 1);
    EXPECT(busy.contains("busy or loading") && !busy.contains("tona start"));
    httplib::Client gone("http://127.0.0.1:" + std::to_string(free_port()));
    const auto refused = gone.Get("/status");
    EXPECT(no_answer_text(refused, "x", 1).contains("tona start"));
}

void test_update_does_not_restart_a_busy_server() {
    SlowServer never(-1);
    // A listener that accepts and does not answer still holds the address, and a restart would cut its work
    EXPECT(tona::update::server_answers(never.url()));
    EXPECT(!tona::update::server_is_idle(never.url()));
    const std::string gone = "http://127.0.0.1:" + std::to_string(free_port());
    EXPECT(!tona::update::server_answers(gone));
    EXPECT(tona::update::server_is_idle(gone));
}

}  // namespace

int main() {
    return run("server_reach", [] {
        test_nothing_listens_is_not_running();
        test_a_slow_answer_is_waited_for_and_named();
        test_a_server_that_never_answers_is_busy_not_down();
        test_the_launcher_waits_for_a_busy_server();
        test_ocr_and_transcribe_say_busy_not_start();
        test_update_does_not_restart_a_busy_server();
    });
}
