// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The rig of the command tests: a checkout in a temporary folder, the status fixture of the data folder, fake services
#pragma once

#include <csignal>
#include <filesystem>
#include <functional>
#include <sstream>

#include "client/commands/commands.h"
#include "client/commands/service_cmd.h"
#include "client/tests/client_testkit.h"
#include "core/service/port.h"

namespace tona::test {

using namespace tona::client;
namespace fs = std::filesystem;

inline std::string g_data;
struct FakeControl : Control {
    std::vector<std::string> calls;
    std::string start() override { return calls.emplace_back("start"), ""; }
    std::string stop() override { return calls.emplace_back("stop"), ""; }
    std::string restart() override { return calls.emplace_back("restart"), ""; }
    std::string download_error;      // what the next download returns
    int signal_during_download = 0;  // a signal the user sends while it runs (Ctrl+C)
    std::string download(const std::string& id, const std::string& drafter, const LineFn& line) override {
        calls.push_back("download " + id + " " + drafter);
        line("fetching " + id + " 50 %");
        if (signal_during_download) std::raise(signal_during_download);
        return download_error;
    }
    std::string remove_error;  // what the next removal returns
    std::string remove(const std::string& id) override { return calls.push_back("remove " + id), remove_error; }
};

struct Rig {
    TempDir dir;
    Env env;
    FakeControl control;
    Services svc;
    std::ostringstream out, err;
    Io io;
    QuickStartWatch watch;  // the restart of `use` and `config set` watches the start: no network, a few ms
    bool server_up = true;
    std::string answer;  // "y" or "n"; empty: no terminal to ask on
    std::string question;
    std::function<void(nlohmann::json&)> edit_status = [](nlohmann::json&) {};  // a variant of the fixture

    // `config set port` looks whether a server runs on the current port: no real port is probed here
    ~Rig() { tona::install::set_port_probe({}); }
    explicit Rig(const std::string& name) : dir(name) {
        tona::install::set_port_probe([](int) { return tona::install::PortState::Free; });
        fs::create_directories(dir.path() / "work");
        env = Env::for_checkout(dir.path().string());
        svc.control = &control;
        svc.status = [this] {
            const std::string file = server_up ? "status-decode.json" : "";
            if (!server_up) return parse_status({}, false, "connection refused");
            nlohmann::json j = nlohmann::json::parse(read_text(g_data + "/" + file));
            edit_status(j);
            return parse_status(j, true, "");
        };
        svc.catalog = [] { return test_catalog(); };
        svc.offer = [] { return test_offer(); };
        svc.doctor = [](const tona::install::Settings&) {
            return std::vector<Check>{{"binaries", true, "work/build/engine/tona-server", ""},
                                      {"port", false, "8662 busy", "tona config set port 8663"}};
        };
        io.out = &out, io.err = &err;
    }
    void ask_with(const std::string& a) {
        answer = a;
        io.ask = [this](const std::string& q) { return question = q, answer == "y"; };
    }
    int run(const std::vector<std::string>& args) {
        out.str(""), err.str("");
        return run_command(args, env, svc, io);
    }
};

}  // namespace tona::test
