// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A server that accepts connections and answers late is busy, not "not running": three stubs (refused, answers after
// 5 s, never answers) against the status fetch, the agent launcher check and the wait for a busy server.
#include <atomic>
#include <stdexcept>
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif
#include <chrono>
#include <sstream>
#include <thread>
#include <vector>

#include "base/io/httplib_include.h"
#include "client/agents/agent_server.h"
#include "client/commands/commands.h"
#include "client/reach_http.h"
#include "client/tests/client_testkit.h"
#include "testing/free_port.h"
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

double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

#ifdef _WIN32
using Sock = SOCKET;
#else
using Sock = int;
#endif

// A socket that is open: the tests do not go on with -1
Sock open_socket() {
    const Sock s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (static_cast<int>(s) < 0) throw std::runtime_error("socket() failed");
    return s;
}

void set_nonblocking(Sock s) {
#ifdef _WIN32
    u_long on = 1;
    ::ioctlsocket(s, FIONBIO, &on);
#else
    ::fcntl(s, F_SETFL, ::fcntl(s, F_GETFL, 0) | O_NONBLOCK);
#endif
}

// A listener that never accepts, with its accept queue filled: Linux drops the next SYN (the connect times out),
// Windows refuses it, macOS resets or refuses it. All mean a busy server and must come out as Silent, not as "not
// running".
void test_a_full_accept_queue_is_busy_not_down() {
    const auto close_socket = [](Sock s) {
#ifdef _WIN32
        ::closesocket(s);
#else
        ::close(s);
#endif
    };
    Sock listener = open_socket();
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    EXPECT(::bind(listener, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0);
    EXPECT(::listen(listener, 1) == 0);
    socklen_t len = sizeof addr;
    ::getsockname(listener, reinterpret_cast<sockaddr*>(&addr), &len);
    const int port = ntohs(addr.sin_port);
    std::vector<Sock> held;
    for (int i = 0; i < 8; ++i) {  // more than the queue holds (backlog 1 holds one or two); the sockets stay open
        Sock c = open_socket();
        set_nonblocking(c);
        sockaddr_in to = addr;
        [[maybe_unused]] const int started = ::connect(c, reinterpret_cast<sockaddr*>(&to), sizeof to);  // pending
        fd_set w;
        FD_ZERO(&w);
        FD_SET(c, &w);
        timeval tv{0, 300000};
        ::select(static_cast<int>(c) + 1, nullptr, &w, nullptr, &tv);
        held.push_back(c);
    }
    const auto t0 = Clock::now();
    EXPECT(server_reach(port, "", 1) == Reach::Silent);
    const ServerView v = fetch_server_view("http://127.0.0.1:" + std::to_string(port));
    EXPECT(!v.up && v.silent);
    EXPECT(seconds_since(t0) < 4);
    for (const Sock s : held) close_socket(s);
    close_socket(listener);
}

void test_nothing_listens_is_not_running() {
    const int port = tona::test::free_port();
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
    EXPECT(!wait_while_busy(tona::test::free_port(), "", 6, out2));  // nothing listens: no wait
}

void test_ocr_and_transcribe_say_busy_not_start() {
    SlowServer never(-1);
    httplib::Client cli(never.url());
    cli.set_read_timeout(1, 0);
    const auto res = cli.Get("/status");
    const std::string busy = no_answer_text(res, never.url(), 1);
    EXPECT(busy.contains("busy or loading") && !busy.contains("tona start"));
    httplib::Client gone("http://127.0.0.1:" + std::to_string(tona::test::free_port()));
    const auto refused = gone.Get("/status");
    EXPECT(no_answer_text(refused, "x", 1).contains("tona start"));
}

void test_update_does_not_restart_a_busy_server() {
    SlowServer never(-1);
    // A listener that accepts and does not answer still holds the address, and a restart would cut its work
    EXPECT(tona::update::server_answers(never.url()));
    EXPECT(!tona::update::server_is_idle(never.url()));
    const std::string gone = "http://127.0.0.1:" + std::to_string(tona::test::free_port());
    EXPECT(!tona::update::server_answers(gone));
    EXPECT(tona::update::server_is_idle(gone));
}

}  // namespace

int main() {
    return run("server_reach", [] {
        test_nothing_listens_is_not_running();
        test_a_full_accept_queue_is_busy_not_down();
        test_a_slow_answer_is_waited_for_and_named();
        test_a_server_that_never_answers_is_busy_not_down();
        test_the_launcher_waits_for_a_busy_server();
        test_ocr_and_transcribe_say_busy_not_start();
        test_update_does_not_restart_a_busy_server();
    });
}
