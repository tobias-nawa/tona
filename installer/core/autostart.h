// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Start of the server at login: optional, off unless the user turns it on (tona setup's "At login", or
// `tona autostart on`). Linux enables the systemd user unit tona-server that tona setup wrote. macOS has no systemd:
// a launchd LaunchAgent runs `<root>/current/bin/tona start --foreground` at login, the start the unit runs on Linux;
// it writes the pid file, so `tona stop` and the updater's restart work on that server too.
#pragma once

#include <string>

#include "core/steps.h"

namespace tona::install {

constexpr const char* kLaunchAgentLabel = "com.tobiasnawa.tona";
constexpr const char* kAgentLaunchAgentLabel = "com.tobiasnawa.tona.agent";

// ~/Library/LaunchAgents/com.tobiasnawa.tona.plist
std::string launch_agent_path();

// ~/Library/LaunchAgents/com.tobiasnawa.tona.agent.plist
std::string agent_launch_agent_path();

// The LaunchAgent for an installation in `root`; the output of the server goes to server.log in the state folder, as
// with `tona start`
std::string render_launch_agent(const std::string& root);

// The LaunchAgent for the always-on tona-agent daemon (#288, #289)
std::string render_agent_launch_agent(const std::string& root);

// Turns the start at login on or off. `now` also starts or stops the service at once (`enable --now` / `disable --now`
// on Linux); with `now == false`, `tona autostart on|off` leaves the running server unchanged.
// Output of the commands goes to `out`; returns an error text, empty on success.
std::string set_autostart(bool macos, const std::string& root, bool on, bool now, const LineFn& out);

// Turns start-at-login for tona-agent on or off (systemd user unit, launchd LaunchAgent, or Windows Run key).
// When `on == false` and `now == true`, also stops any running tona-agent process (systemd `--now` or Windows
// taskkill).
std::string set_agent_autostart(bool macos, const std::string& root, bool on, bool now, const LineFn& out);

// Whether the server starts at login
bool autostart_on(bool macos);

// Whether tona-agent starts at login
bool agent_autostart_on(bool macos);

// Writes the systemd user unit files and runs daemon-reload (enabling with --now when `enable` is true, or disabling
// an already-enabled unit when `enable` is false). When `systemd --user` is unavailable and `enable` is false, writes
// the files, warns, and returns 0.
int install_systemd_unit(const std::string& root, const std::string& unit_dir, bool enable, const LineFn& out);

}  // namespace tona::install
