// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the Start page of a server that is not running shows: the checks of `tona doctor`, a free port to offer when the
// configured one is taken, whether the server ended without a stop, and whether there is a log to read.
#pragma once

#include <vector>

#include "client/commands/doctor.h"
#include "client/env.h"

namespace tona::client {

struct DownFindings {
    std::vector<Check> checks;
    int free_port = 0;  // the next port after the configured one that nobody holds, 0 when none
    bool ended_without_stop = false;
    bool has_log = true;  // false when the log file of the background server is missing or empty
};

// The server ended without a stop after a start that went well: a crash. A start that failed also leaves the pid file;
// its failure line in the log says what happened, so that is no crash.
bool crashed_after_start(const Env& env);

// Slow (runs the checks, probes ports): called from the slow refresh of the centre, not from the drawing thread
DownFindings find_down(const Env& env);

}  // namespace tona::client
