// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/down_findings.h"

#include <filesystem>

#include "client/background.h"
#include "client/server_log.h"

namespace tona::client {

namespace fs = std::filesystem;

namespace {

bool has_log_file(const std::string& path) {
    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    return !ec && size > 0;
}

}  // namespace

bool crashed_after_start(const Env& env) { return server_ended_without_stop(env) && last_start_error(env).empty(); }

DownFindings find_down(const Env& env) {
    DownFindings d;
    const Facts facts = gather_facts(env, load_settings(env));
    d.checks = run_checks(facts);
    // Another port is offered only while ours is really taken by another program: otherwise "Start" is the way and
    // tona.conf keeps its port
    if (facts.port_state == PortState::Busy && facts.running_port == 0)
        for (int p = env.port + 1; p < env.port + 20 && !d.free_port; p++)
            if (probe_port(p) == PortState::Free) d.free_port = p;
    d.ended_without_stop = facts.last_error.empty() && server_ended_without_stop(env);
    // Only the background server has a log file; under a systemd unit the journal is read
    d.has_log = !env.background() || has_log_file(env.server_log());
    return d;
}

}  // namespace tona::client
