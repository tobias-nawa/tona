// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The rig of the control centre tests: a friend that reaches the private actions, a fake control and test options.
#pragma once

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>
#ifndef _WIN32
#include <unistd.h>
#endif

#include "client/app.h"
#include "client/control.h"
#include "client/env.h"
#include "client/tests/client_testkit.h"
#include "core/policy/use_policy.h"
#include "core/sys.h"
#include "offer/offer.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace tona::client {

// Friend of Center: reaches the private action and the state it leaves behind
struct CenterProbe {
    static void start_on(Center& c, int port) {
        c.ui_.free_port = port;
        c.do_start(true);
    }
    static void switch_to(Center& c, const std::string& id) { c.do_switch(id); }
    static void wait_idle_and_drain(Center& c) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (c.busy_ && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        c.drain_posted();
    }
    static std::vector<std::string> accepted(const Center& c) { return c.accepted_policies(); }
    static UiState& ui(Center& c) { return c.ui_; }
    static void fetch_policy(Center& c, const std::string& id) {
        c.do_fetch_policy(id);
        for (std::thread& t : c.workers_) t.join();
        c.workers_.clear();
        c.drain_posted();
    }
    static void accept_policy(Center& c, const std::string& id) {
        c.do_accept_policy(id);
        wait_idle_and_drain(c);
    }
    static void set_updater(Center& c, std::unique_ptr<update::Updater> u) { c.updater_ = std::move(u); }
    static bool quit(const Center& c) { return c.quit_; }
    static bool stop_on_exit(const Center& c) { return c.stop_on_exit_; }
    static bool show_log(const Center& c) { return c.show_log_; }
    static const std::vector<std::string>& argv(const Center& c) { return c.exec_.argv; }
    static const ExecRequest& exec(const Center& c) { return c.exec_; }
    static Env env(const Center& c) { return c.current_env(); }
    static void start_slow(Center& c) {
        c.slow_ = std::thread([&c] { c.refresh_slow(); });
    }
    static void stop_threads(Center& c) { c.stop_threads(); }
    static bool slow_joinable(const Center& c) { return c.slow_.joinable(); }
    static size_t worker_count(const Center& c) { return c.workers_.size(); }
    static void set_server_down(Center& c, int v) { c.server_down_ = v; }
    static void apply(Center& c, const Action& a) { c.apply(a); }
    static void tick(Center& c) { c.tick(); }
    static void refresh_loaded(Center& c) { c.refresh_loaded(); }
    static void refresh_update(Center& c) { c.refresh_update(); }
    static void set_busy(Center& c, bool on) { c.busy_ = on; }
    static void background(Center& c, const std::string& w, std::function<std::string()> fn) {
        c.background(w, std::move(fn));
    }
#ifndef _WIN32
    static void read_keys_from(Center& c, int fd) { c.input_fd_ = fd, c.read_keys(); }
#endif
};

}  // namespace tona::client

namespace {

constexpr int kOldPort = 8680, kNewPort = 8681;

struct FakeControl : Control {
    std::string start_error, stop_error, restart_error, remove_error;
    int starts = 0, stops = 0, restarts = 0;
    std::vector<std::string> downloads, removes;
    std::function<void()> on_start;  // looks at the machine at the moment the server would start
    std::string start() override {
        if (on_start) on_start();
        return starts++, start_error;
    }
    std::string stop() override { return stops++, stop_error; }
    std::string restart() override { return restarts++, restart_error; }
    std::string download(const std::string& id, const std::string&, const LineFn& on_line) override {
        if (on_line) on_line("fetching " + id);
        return downloads.push_back(id), "";
    }
    std::string remove(const std::string& id) override { return removes.push_back(id), remove_error; }
};

Env checkout_on(const TempDir& dir) {
    fs::create_directories(dir.path() / "work");
    Env env = Env::for_checkout(dir.path().string());
    env.port = kOldPort;
    return env;
}

// A loopback url on a test port (no live server; checkout updater stays disabled and spawns no thread)
CenterOptions local_opts() {
    CenterOptions o;
    o.url = "http://127.0.0.1:8680";
    return o;
}

// A non-loopback url: remote monitoring only (no updater, no local server control)
CenterOptions remote(const std::string& url = "http://example.invalid:8680") {
    CenterOptions o;
    o.url = url;
    return o;
}

}  // namespace
