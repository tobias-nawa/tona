// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The restart rule of the background server (macOS, Windows, Linux without systemd): `tona start --foreground` stays
// as the parent of the server and starts it again after a crash, as the systemd unit does on Linux. Same rule on every
// platform (core/unit.h): restart after a failure, never after a stop that was asked for, at most `burst` starts within
// `window`, and a pause of `delay` between two starts so that a GPU that just hung is not reset in a loop.
//
// This file holds the platform-neutral loop. The platform parts (process, stop request) come in as hooks, so the rule
// is tested on Linux with a fake clock; supervisor_run.cpp supplies the POSIX and the Windows hooks.
#pragma once

#include <chrono>
#include <deque>
#include <functional>
#include <optional>
#include <string>

#include "base/stop_event.h"
#include "core/unit.h"

namespace tona::client {

using SupClock = std::chrono::steady_clock;

// How the server process ended: an exit code, or the signal that ended it (POSIX; 0 when it exited)
struct ChildExit {
    int code = 0;
    int signal = 0;
};

// The end that Restart=on-failure restarts: a code other than 0, or a signal other than the ones of a normal stop
// (SIGHUP, SIGINT, SIGTERM, SIGPIPE)
bool is_failure(const ChildExit& e);

// "exit code 1" or "signal 11"
std::string describe(const ChildExit& e);

struct RestartLimits {
    int burst = install::kRestartBurst;
    std::chrono::milliseconds window = std::chrono::seconds(install::kRestartWindowSeconds);
    std::chrono::milliseconds delay = std::chrono::seconds(install::kRestartDelaySeconds);
    // How long the server gets to stop after a stop request before it is ended (base/stop_event.h)
    std::chrono::milliseconds stop_grace = std::chrono::milliseconds(base::kServerStopGraceMs);
};

// The starts of the last `window`; a start is allowed while fewer than `burst` of them are in it
class StartLedger {
public:
    StartLedger(int burst, std::chrono::milliseconds window) : burst_(burst), window_(window) {}
    bool can_start(SupClock::time_point at);
    void record(SupClock::time_point at) { starts_.push_back(at); }
    int in_window(SupClock::time_point at);

private:
    void prune(SupClock::time_point at);
    int burst_;
    std::chrono::milliseconds window_;
    std::deque<SupClock::time_point> starts_;
};

struct SupervisorHooks {
    std::function<bool()> spawn;  // starts the server; false: it cannot be started
    // Waits at most `ms` for the end of the server; nullopt: it runs on
    std::function<std::optional<ChildExit>(std::chrono::milliseconds ms)> wait;
    std::function<bool()> stop_requested;  // `tona stop`, the updater, a signal, or Ctrl+C asked this process to stop
    std::function<void()> ask_stop;        // asks the server to stop (SIGTERM; Windows: the stop event)
    std::function<void()> kill;            // ends the server at once
    std::function<void(std::chrono::milliseconds)> sleep;  // returns early when a stop was requested
    std::function<SupClock::time_point()> now;
    std::function<void(const std::string&)> log;  // one line of the log (server.log)
    std::string log_hint;                         // "log: <path>", appended to the line that says it gave up
    // The last error the server wrote before it ended (its own words: "cannot listen on ...", "out of memory"), empty
    // when it wrote none; named in the line that says it gave up
    std::function<std::string()> reason;
    // True while the server is down and waits to be started again, false when it runs again or the supervisor ends
    std::function<void(bool)> restarting;
};

// Stopped: a stop was asked for (no restart). Finished: the server ended without a failure (a clean exit, such as the
// idle exit). GaveUp: the server failed `burst` times within `window`.
enum class SupervisorEnd { Stopped, Finished, GaveUp };

struct SupervisorResult {
    SupervisorEnd end = SupervisorEnd::Stopped;
    int starts = 0;
    ChildExit last;
};

SupervisorResult supervise(const SupervisorHooks& h, const RestartLimits& limits = {});

// The exit code of `tona start --foreground` for the end: 1 when it gave up, else 0
int exit_code_of(SupervisorEnd end);

}  // namespace tona::client
