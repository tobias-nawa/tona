// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A stand-in for tona-server's /status endpoint on 127.0.0.1, for the switch and updater tests
#pragma once

#include <atomic>
#include <string>
#include <thread>

#include "update/tests/update_testkit.h"

namespace tona::test {

// Stands in for tona-server's /status; the restart hook decides how it behaves after each "restart"
class FakeStatus {
public:
    enum class Mode { Idle, Busy, Loading, Error };

    explicit FakeStatus(std::string required_key = "", bool serve_health = false)
        : required_key_(std::move(required_key)) {
        svr_.Get("/status", [this](const httplib::Request& req, httplib::Response& res) {
            if (!required_key_.empty() && req.get_header_value("Authorization") != "Bearer " + required_key_) {
                res.status = 401;
                res.set_content(R"({"error":"unauthorized"})", "application/json");
                return;
            }
            res.set_content(body().dump(), "application/json");
        });
        if (serve_health) {
            svr_.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
                if (mode_.load() == Mode::Loading) {
                    res.status = 503;
                    res.set_content(R"({"status":"loading","state":"loading","model":"m"})", "application/json");
                    return;
                }
                res.set_content(R"({"status":"ok","state":"loaded","model":"m","n_ctx":65536})", "application/json");
            });
        }
        port_ = svr_.bind_to_any_port("127.0.0.1");
        thread_ = std::thread([this] { svr_.listen_after_bind(); });
        svr_.wait_until_ready();
    }
    ~FakeStatus() {
        svr_.stop();
        thread_.join();
    }
    FakeStatus(const FakeStatus&) = delete;
    FakeStatus& operator=(const FakeStatus&) = delete;

    std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }
    void set(Mode m) { mode_ = m; }

private:
    json body() const {
        switch (mode_.load()) {
            case Mode::Idle:
                return {{"ready", true}, {"engine", {{"state", "idle"}, {"queue", 0}, {"active", json::array()}}}};
            case Mode::Busy:
                return {{"ready", true}, {"engine", {{"state", "decode"}, {"queue", 0}, {"active", json::array({1})}}}};
            case Mode::Loading:
                return {{"ready", false}};
            case Mode::Error:
                return {{"ready", true}, {"error", "load failed"}};
        }
        return {};
    }

    std::string required_key_;
    httplib::Server svr_;
    std::thread thread_;
    int port_ = 0;
    std::atomic<Mode> mode_{Mode::Idle};
};

}  // namespace tona::test
