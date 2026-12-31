// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona start --foreground`: the one way the server starts. The systemd unit, the macOS LaunchAgent and the Windows Run
// key run exactly this command, so the settings live in one place (tona.conf) and a change takes effect at the next
// start. It reads them. Under systemd it then becomes tona-server (exec: the unit tracks the pid and restarts a failed
// server). Without a service manager (macOS, Windows, Linux without systemd) it stays as the supervisor of the server
// and starts it again after a crash by the same rule (supervisor.h); the pid file names the supervisor.
#pragma once

#include <iosfwd>
#include <string>

#include "client/env.h"
#include "core/unit.h"

namespace tona::client {

struct ForegroundPlan {
    install::ServerLaunch launch;
    double ram_gb = 0;  // the RAM limit to enforce as MemoryMax under systemd
    std::string error;  // set: nothing can start
    std::string note;   // set: the server starts, but without something the settings ask for
};

// The command line and environment of the server from the settings of the installation
ForegroundPlan plan_foreground(const Env& env);

// The name of the systemd unit a process runs in ("" outside systemd), from the text of /proc/<pid>/cgroup
std::string own_unit_name(const std::string& cgroup_text);

// systemd cgroup resource-control assignments applied via `systemctl --user set-property --runtime`
std::string memory_property_args(double ram_gb);

// Applies the plan and starts the server. Under systemd this process becomes the server and returns only on failure
// (1, message on `err`); otherwise it returns when the server was stopped, ended cleanly, or failed too often (1).
int run_foreground(const Env& env, std::ostream& err);

}  // namespace tona::client
