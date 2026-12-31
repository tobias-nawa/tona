// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The server as a background process of the user, for platforms without a service manager: Windows (the same design as
// macOS, which does it through sh). `tona start` runs `tona start --foreground` detached, with its output in
// server.log; that process writes the pid file and the server is its child, so ending it ends the server.
#pragma once

#include <chrono>
#include <iosfwd>

#include "client/env.h"

namespace tona::client {

// How long a start waits to see the server survive. A test shortens it; the default is the production value.
int& background_start_wait_ms();

// Starts the background server. Prints "already running" when the pid file names a live tona or tona-server, else
// starts one and prints nothing; 0 on success, 1 when it did not start (the reason on `out`).
int start_background(const Env& env, std::ostream& out);

// Ends the background server named by the pid file and waits for it (at most 30 s). Prints "not running" when there is
// none (and removes a stale pid file), else nothing; 0 on success, 1 when it could not be ended.
int stop_background(const Env& env, std::ostream& out);

// What the pid file says, read once: no file, a file that a starting server is rewriting (empty and younger than
// `max_age`), a live tona or tona-server, or a file whose process is gone (also an empty file older than `max_age`)
enum class PidState { Absent, BeingWritten, Alive, Gone };
PidState server_pid_state(const Env& env, std::chrono::milliseconds max_age);

// True while the supervisor of the background server waits to start a crashed server again (supervisor.h): the
// process of the pid file is alive, the server is not
bool server_restarting(const Env& env);

// True when a pid file is left but its process is gone: the background server ended without `tona stop` (a crash, a
// kill, a reboot). A stop and a start that failed both remove the pid file. The time of the end is not recorded.
bool server_ended_without_stop(const Env& env);

// The program names a pid file may name: a pid that now belongs to another program is never ended
bool is_our_process_name(const std::string& name);

}  // namespace tona::client
