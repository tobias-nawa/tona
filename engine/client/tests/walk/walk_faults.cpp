// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/tests/walk/walk_faults.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <thread>

#include "base/io/httplib_include.h"
#include "client/feed.h"
#include "client/views/term.h"
#include "testing/test_support.h"
#include "update/updater.h"

namespace tona::walk {

using namespace tona::client;

const char* name_of(Fault f) {
    switch (f) {
        case Fault::None:
            return "ok";
        case Fault::Down:
            return "down";
        case Fault::Slow:
            return "slow";
        case Fault::Http500:
            return "http500";
        case Fault::BadJson:
            return "bad-json";
        case Fault::NotObject:
            return "not-object";
        case Fault::TooBig:
            return "too-big";
    }
    return "";
}

namespace {

constexpr int kSlowSeconds = 3;  // longer than the 2 s read timeout of the poller

class FakeServer {
public:
    explicit FakeServer(httplib::Server::Handler on_get) {
        svr_.Get(".*", std::move(on_get));
        port_ = svr_.bind_to_any_port("127.0.0.1");
        thread_ = std::thread([this] { svr_.listen_after_bind(); });
        svr_.wait_until_ready();
    }
    ~FakeServer() { stop(); }
    void stop() {
        svr_.stop();
        if (thread_.joinable()) thread_.join();
    }
    int port() const { return port_; }

private:
    httplib::Server svr_;
    std::thread thread_;
    int port_ = 0;
};

void answer(Fault fault, const std::string& doc, httplib::Response& res) {
    switch (fault) {
        case Fault::Slow:
            std::this_thread::sleep_for(std::chrono::seconds(kSlowSeconds));
            res.set_content(doc, "application/json");
            break;
        case Fault::Http500:
            res.status = 500, res.set_content("internal error", "text/plain");
            break;
        case Fault::BadJson:
            res.set_content("{\"ready\": tru", "application/json");
            break;
        case Fault::NotObject:
            res.set_content("[1, 2, 3]", "application/json");
            break;
        case Fault::TooBig:
            res.set_content(std::string((size_t(2) << 20) + 10, ' ') + doc, "application/json");
            break;
        case Fault::None:
        case Fault::Down:
            res.set_content(doc, "application/json");
            break;
    }
}

int closed_port() {
    FakeServer s([](const httplib::Request&, httplib::Response&) {});
    const int port = s.port();
    s.stop();
    return port;
}

}  // namespace

void poll_fault(UiState& ui, Fault fault, const std::string& status_doc) {
    std::unique_ptr<FakeServer> server;
    int port = 0;
    if (fault == Fault::Down) {
        port = closed_port();
    } else {
        server = std::make_unique<FakeServer>(
            [&](const httplib::Request&, httplib::Response& res) { answer(fault, status_doc, res); });
        port = server->port();
    }
    top::Shared shared;
    std::atomic<bool> quit{false}, show_log{false};
    top::PollerConfig cfg{"http://127.0.0.1:" + std::to_string(port), false, true, &quit, &show_log, [] {}};
    std::thread poller([&] { top::poll_status(shared, cfg); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        {
            std::lock_guard lk(shared.mu);
            if (shared.up || !shared.error.empty()) break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    quit = true;
    poller.join();
    fill_from_feed(ui, shared);
}

void check_update_fault(UiState& ui, int http_status) {
    FakeServer server([&](const httplib::Request&, httplib::Response& res) {
        res.status = http_status, res.set_content("not found", "text/plain");
    });
    test::TempDir dir("walk-update");
    update::UpdateEnv env;
    env.layout.root = dir.path();
    env.base = {"http://127.0.0.1:" + std::to_string(server.port()), true, ""};
    env.fetch.allow_http_loopback = true;
    update::SwitchConfig sw = update::default_switch_config(env.layout, "http://127.0.0.1:1", false);
    update::Updater updater(std::move(env), std::move(sw), true);
    updater.set_checks(true);
    updater.check_now();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (updater.busy() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    ui.update = update_info_of(updater.view());
    ui.update.enabled = true;
    ui.update.user_requested = true;
}

}  // namespace tona::walk
