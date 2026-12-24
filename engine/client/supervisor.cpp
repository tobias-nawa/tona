// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/supervisor.h"

#include <csignal>
#include <format>

namespace tona::client {

namespace {

using std::chrono::milliseconds;

constexpr milliseconds kPoll{100};
constexpr milliseconds kKillWait{5000};

#ifdef _WIN32
constexpr int kSigHup = 1, kSigInt = 2, kSigTerm = 15, kSigPipe = 13;
#else
constexpr int kSigHup = SIGHUP, kSigInt = SIGINT, kSigTerm = SIGTERM, kSigPipe = SIGPIPE;
#endif

// Minutes for the sentence "within 10 minutes"; a window under a minute (a test) is spelled in seconds
std::string span(milliseconds w) {
    const auto s = std::chrono::duration_cast<std::chrono::seconds>(w).count();
    if (s >= 60 && s % 60 == 0) return std::format("{} minute{}", s / 60, s / 60 == 1 ? "" : "s");
    return std::format("{} second{}", s, s == 1 ? "" : "s");
}

// Waits for the end of the server. A stop request while it runs is passed on once; a server that does not end within
// the grace time is killed. Returns the end, and whether a stop was asked for.
std::pair<ChildExit, bool> await_end(const SupervisorHooks& h, const RestartLimits& lim) {
    bool stopping = false;
    SupClock::time_point deadline{};
    for (;;) {
        if (const auto e = h.wait(kPoll)) return {*e, stopping};
        if (!stopping && h.stop_requested()) {
            stopping = true;
            h.ask_stop();
            deadline = h.now() + lim.stop_grace;
        } else if (stopping && h.now() >= deadline) {
            h.log("tona: the server did not stop within " + span(lim.stop_grace) + "; ending it");
            h.kill();
            deadline = h.now() + kKillWait;
        }
    }
}

SupervisorResult supervise_loop(const SupervisorHooks& h, const RestartLimits& lim) {
    SupervisorResult r;
    StartLedger ledger(lim.burst, lim.window);
    for (;;) {
        if (h.stop_requested()) return r.end = SupervisorEnd::Stopped, r;
        if (h.restarting) h.restarting(false);
        ledger.record(h.now());
        r.starts++;
        const bool spawned = h.spawn();
        const auto [exit, stopped] = spawned ? await_end(h, lim) : std::pair<ChildExit, bool>{{1, 0}, false};
        r.last = exit;
        if (stopped || h.stop_requested()) return r.end = SupervisorEnd::Stopped, r;
        if (spawned && !is_failure(exit)) return r.end = SupervisorEnd::Finished, r;
        // The next start is judged at the time it would happen, so the verdict comes now and not after the pause
        if (!ledger.can_start(h.now() + lim.delay)) {
            const std::string why = h.reason ? h.reason() : std::string();
            h.log(
                std::format("Error: the server ended {} times within {} and is not started again (last end: {}{}). "
                            "Start it with tona start. {}",
                            lim.burst, span(lim.window), describe(exit), why.empty() ? "" : "; " + why, h.log_hint));
            return r.end = SupervisorEnd::GaveUp, r;
        }
        h.log(std::format("tona: the server ended ({}); starting it again in {}", describe(exit), span(lim.delay)));
        if (h.restarting) h.restarting(true);
        h.sleep(lim.delay);
    }
}

}  // namespace

bool is_failure(const ChildExit& e) {
    if (e.signal == 0) return e.code != 0;
    return e.signal != kSigHup && e.signal != kSigInt && e.signal != kSigTerm && e.signal != kSigPipe;
}

std::string describe(const ChildExit& e) {
    return e.signal ? std::format("signal {}", e.signal) : std::format("exit code {}", e.code);
}

void StartLedger::prune(SupClock::time_point at) {
    while (!starts_.empty() && at - starts_.front() >= window_) starts_.pop_front();
}

bool StartLedger::can_start(SupClock::time_point at) {
    prune(at);
    return static_cast<int>(starts_.size()) < burst_;
}

int StartLedger::in_window(SupClock::time_point at) {
    prune(at);
    return static_cast<int>(starts_.size());
}

int exit_code_of(SupervisorEnd end) { return end == SupervisorEnd::GaveUp ? 1 : 0; }

SupervisorResult supervise(const SupervisorHooks& h, const RestartLimits& lim) {
    const SupervisorResult r = supervise_loop(h, lim);
    if (h.restarting) h.restarting(false);
    return r;
}

}  // namespace tona::client
