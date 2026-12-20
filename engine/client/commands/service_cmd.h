// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona start | stop | restart | autostart`: the server in the background. A checkout does it through `just` (the same
// recipes a developer uses), a release installation through the systemd user unit tona-server that tona setup wrote
// (macOS: a background process of `tona start --foreground`). The output of the underlying command is shown as it
// comes.
#pragma once

#include <chrono>
#include <functional>
#include <iosfwd>
#include <string>
#include <vector>

#include "client/env.h"
#include "client/views/server_view.h"

namespace tona::client {

// How `tona start` finds out whether the start worked. The server listens a moment after its process begins and reads
// the header of the model right after (engine/apps/tona_server.cpp: bind, HTTP thread, load_now), so a start that is
// going to fail on a missing or broken file, a busy port or a missing model ends within about a second. Four seconds
// also cover a slow disk and the unit start of the service manager; a model that loads for minutes is no reason to
// hold the command: the progress is `tona status`. A start whose model loads longer than this returns after the
// wait with "the model is loading".
inline constexpr std::chrono::milliseconds kStartWatchWait{4000};
inline constexpr std::chrono::milliseconds kStartWatchStep{100};

// What the watch asks; tests replace the members (an empty function is the real question)
struct StartWatch {
    std::function<ServerView(const Env&)> status;  // GET /status of the server
    std::function<bool(const Env&)> ended;         // the server process (macOS, Windows, no systemd) or unit is gone
    std::chrono::milliseconds wait = kStartWatchWait, step = kStartWatchStep;
};
StartWatch& start_watch();

// The line after a restart that some other command did (`tona use`, `tona config set agents`): the same "started on
// port N" / "the model is loading" / "the server did not start" text as `tona start`. Returns 0 when the server is
// up or loading, 1 when the start failed.
int report_server_start(const Env& env, std::ostream& out);

// True for the words this module runs
bool is_service_command(const std::string& word);

// Runs `action` (start, stop or restart); returns an exit code (0 ok, 1 failed)
int run_service_command(const Env& env, const std::string& action, std::ostream& out);

// The command line of `tona start|stop|restart [args]`: `--help` or `-h` prints the usage on `out` and returns 0, any
// other argument prints an error and the usage on `err` and returns 2; in both cases nothing is started or stopped.
// Without arguments it runs the action (run_service_command).
// The usage of start, stop and restart: what the command accepts, with its one line of what it does
std::string service_usage(const std::string& action);

int run_service_args(const Env& env, const std::string& action, const std::vector<std::string>& args, std::ostream& out,
                     std::ostream& err);

// `tona autostart on|off|status` (release installation): the start of the server at login (core/autostart.h). Exit
// code 0 ok, 1 failed, 2 wrong argument or a checkout.
int run_autostart_command(const Env& env, const std::string& arg, std::ostream& out, std::ostream& err);

// Error text when this is neither a checkout nor a release installation (the program was copied somewhere else), else
// empty
std::string layout_error(const Env& env);

}  // namespace tona::client
