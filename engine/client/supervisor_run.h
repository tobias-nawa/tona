// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The process side of the supervisor (supervisor.h): POSIX with fork and signals, Windows with a job object and the
// stop event (base/stop_event.h).
#pragma once

#include <iosfwd>
#include <string>
#include <vector>

#include "client/supervisor.h"

namespace tona::client {

// Runs `argv` as the supervised server and returns when a stop was asked for, the server ended cleanly, or it failed
// too often (exit code 1; see exit_code_of). The environment and the folder are the caller's. The lines of the
// supervisor go to `err`, which is the server log of a background start. While the server is down between two starts,
// the file `restarting_file` (when not empty) exists: the updater and `tona start` read it as "the server ended". A
// stop request is SIGTERM, SIGINT or SIGHUP on POSIX, and on Windows the stop event or a console event (Ctrl+C, close,
// logoff, shutdown).
int run_supervised(const std::vector<std::string>& argv, const std::string& log_file,
                   const std::string& restarting_file, const RestartLimits& limits, std::ostream& err);

}  // namespace tona::client
