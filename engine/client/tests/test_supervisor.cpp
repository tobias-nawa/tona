// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The restart rule of the background server (client/supervisor.h) with a fake clock and a fake server: restart after a
// failure, never after a stop, the limit, the pause, and the line that says why it gave up. The same numbers as the
// systemd unit of Linux (core/unit.h). Then real processes (client/supervisor_run.h, POSIX): a server that crashes
// comes back, one that was stopped does not, one that fails at every start is given up on. Windows has its own process
// code (job object, stop event) and is tested on a Windows machine with tools/e2e_cpu.py.
#include <chrono>
#include <csignal>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "client/supervisor.h"
#include "client/supervisor_run.h"
#include "client/tests/client_testkit.h"
#include "core/sys.h"
#include "testing/test_support.h"

using namespace tona::client;
using std::chrono::milliseconds;
using std::chrono::seconds;
namespace ins = tona::install;

namespace {

// One run of the server: how it ends, after how long (a fake clock moves with the waits), and a stop request the
// supervisor gets while it runs (-1: none)
struct Run {
    ChildExit exit{};
    milliseconds lasts{1000};
    milliseconds stop_at{-1};
    bool ignores_stop = false;
};

struct Rig {
    std::vector<Run> runs;
    size_t next = 0;
    SupClock::time_point clock = SupClock::time_point{} + std::chrono::hours(1);
    milliseconds running_for{0};
    bool stop = false;
    bool child_up = false;
    bool stop_sent = false, killed = false;
    std::vector<std::string> log;
    std::vector<milliseconds> pauses;
    int spawns = 0;
    bool spawn_fails = false;

    SupervisorHooks hooks() {
        SupervisorHooks h;
        h.log_hint = "log: server.log";
        h.reason = [] { return std::string("out of memory"); };
        h.now = [this] { return clock; };
        h.log = [this](const std::string& l) { log.push_back(l); };
        h.spawn = [this] {
            if (spawn_fails) return false;
            spawns++;
            child_up = true;
            running_for = milliseconds(0);
            stop_sent = false;
            return true;
        };
        h.wait = [this](milliseconds ms) -> std::optional<ChildExit> {
            const Run& r = runs.at(next);
            if (r.stop_at.count() >= 0 && running_for >= r.stop_at) stop = true;
            const bool ends_now = killed || (stop_sent && !r.ignores_stop);
            if (!ends_now && running_for + ms < r.lasts) {
                running_for += ms;
                clock += ms;
                return std::nullopt;
            }
            if (!ends_now) clock += r.lasts - running_for;
            child_up = killed = false;
            next++;
            return r.exit;
        };
        h.stop_requested = [this] { return stop; };
        h.ask_stop = [this] { stop_sent = true; };
        h.kill = [this] { killed = true; };
        h.sleep = [this](milliseconds ms) {
            pauses.push_back(ms);
            if (!stop) clock += ms;
        };
        return h;
    }
};

void test_numbers_are_the_unit_numbers() {
    const RestartLimits d;
    EXPECT(d.burst == 3);
    EXPECT(d.window == seconds(600));
    EXPECT(d.delay == seconds(30));
    EXPECT(d.burst == ins::kRestartBurst && d.window == seconds(ins::kRestartWindowSeconds));
}

void test_failure_kinds() {
    EXPECT(!is_failure({0, 0}));
    EXPECT(is_failure({1, 0}));
    EXPECT(is_failure({75, 0}));  // the stall exit of the server
#ifndef _WIN32
    EXPECT(is_failure({0, SIGSEGV}));
    EXPECT(is_failure({0, SIGKILL}));  // the memory killer
    for (const int s : {SIGTERM, SIGINT, SIGHUP, SIGPIPE}) EXPECT(!is_failure({0, s}));
#endif
    EXPECT(describe({3, 0}) == "exit code 3");
    EXPECT(describe({0, 11}) == "signal 11");
}

void test_crash_restarts_after_the_pause() {
    Rig r;
    r.runs = {{{1, 0}}, {{0, 0}, milliseconds(5000)}};
    const SupervisorResult res = supervise(r.hooks());
    EXPECT(res.end == SupervisorEnd::Finished && res.starts == 2 && r.spawns == 2);
    EXPECT(r.pauses.size() == 1 && r.pauses[0] == seconds(30));  // a GPU that just hung is not reset at once
    EXPECT(r.log.size() == 1 && r.log[0].contains("exit code 1") && r.log[0].contains("30 seconds"));
    EXPECT(exit_code_of(res.end) == 0);
}

void test_a_clean_end_is_not_restarted() {
    Rig r;
    r.runs = {{{0, 0}}};  // the idle exit
    const SupervisorResult res = supervise(r.hooks());
    EXPECT(res.end == SupervisorEnd::Finished && res.starts == 1 && r.pauses.empty());
}

void test_a_stop_is_never_restarted() {
    Rig r;
    // The server ends with a failure code while it stops: still a stop
    r.runs = {{{1, 0}, seconds(60), seconds(5)}};
    const SupervisorResult res = supervise(r.hooks());
    EXPECT(res.end == SupervisorEnd::Stopped && res.starts == 1 && r.stop_sent && !r.killed);
    EXPECT(r.pauses.empty() && exit_code_of(res.end) == 0);
}

void test_a_stop_before_the_start_and_in_the_pause() {
    Rig a;
    a.stop = true;
    EXPECT(supervise(a.hooks()).end == SupervisorEnd::Stopped && a.spawns == 0);
    Rig b;
    b.runs = {{{1, 0}}};
    SupervisorHooks h = b.hooks();
    h.sleep = [&b](milliseconds) { b.stop = true; };  // `tona stop` arrives during the 30 s
    const SupervisorResult res = supervise(h);
    EXPECT(res.end == SupervisorEnd::Stopped && b.spawns == 1);
}

void test_a_server_that_ignores_the_stop_is_killed_after_the_grace_time() {
    Rig r;
    r.runs = {{{0, 9}, seconds(600), seconds(1), true}};
    const SupervisorResult res = supervise(r.hooks());
    EXPECT(res.end == SupervisorEnd::Stopped && r.stop_sent && !r.child_up);
    bool said = false;
    for (const std::string& l : r.log) said = said || l.contains("did not stop");
    EXPECT(said);
}

void test_a_server_that_fails_at_every_start_gives_up() {
    Rig r;
    r.runs = {{{1, 0}}, {{1, 0}}, {{1, 0}}, {{1, 0}}};
    const SupervisorResult res = supervise(r.hooks());
    EXPECT(res.end == SupervisorEnd::GaveUp && res.starts == 3 && r.spawns == 3);  // 3 starts, as StartLimitBurst=3
    EXPECT(r.pauses.size() == 2);  // no pause after the last: the verdict comes at once
    const std::string& last = r.log.back();
    EXPECT(last.starts_with("Error:") && last.contains("3 times within 10 minutes") &&
           last.contains("exit code 1; out of memory"));
    EXPECT(last.contains("tona start") && last.contains("log: server.log"));
    EXPECT(exit_code_of(res.end) == 1);
}

void test_a_server_that_ran_long_enough_starts_again_after_the_window() {
    Rig r;
    // two quick failures, then a failure after 11 minutes: the window moved on, so this one is restarted
    r.runs = {{{1, 0}}, {{1, 0}}, {{1, 0}, std::chrono::minutes(11)}, {{0, 0}}};
    const SupervisorResult res = supervise(r.hooks());
    EXPECT(res.end == SupervisorEnd::Finished && res.starts == 4);
}

void test_a_start_that_cannot_run_counts_as_a_failure() {
    Rig r;
    r.spawn_fails = true;
    const SupervisorResult res = supervise(r.hooks());
    EXPECT(res.end == SupervisorEnd::GaveUp && res.starts == 3 && r.spawns == 0);
}

void test_ledger() {
    const auto t0 = SupClock::time_point{} + std::chrono::hours(1);
    StartLedger l(2, seconds(10));
    EXPECT(l.can_start(t0));
    l.record(t0);
    l.record(t0 + seconds(1));
    EXPECT(!l.can_start(t0 + seconds(2)) && l.in_window(t0 + seconds(2)) == 2);
    EXPECT(l.can_start(t0 + seconds(10)) && l.in_window(t0 + seconds(10)) == 1);  // the first start is out at 10 s
}

namespace fs = std::filesystem;
using namespace tona::test;

#ifndef _WIN32

RestartLimits quick() {
    RestartLimits l;
    l.delay = milliseconds(150);
    l.window = std::chrono::seconds(30);
    l.stop_grace = milliseconds(1500);
    return l;
}

// A shell script that stands for the server; `body` runs under /bin/sh
std::string script(const fs::path& dir, const std::string& name, const std::string& body) {
    const fs::path p = dir / name;
    std::ofstream(p) << "#!/bin/sh\n" << body << "\n";
    fs::permissions(p, fs::perms::owner_all);
    return p.string();
}

int starts_in(const fs::path& counter) {
    std::ifstream in(counter);
    int n = 0;
    for (std::string l; std::getline(in, l);) n++;
    return n;
}

void test_a_crash_comes_back_and_a_clean_end_stays_ended() {
    TempDir d("supervisor-run");
    const fs::path counter = d.path() / "starts";
    // fails the first two times, ends cleanly the third
    const std::string s = script(d.path(), "server",
                                 "echo x >> " + counter.string() + "\nn=$(wc -l < " + counter.string() +
                                     ")\n[ \"$n\" -ge 3 ] && exit 0\nexit 1");
    std::ostringstream err;
    EXPECT(run_supervised({s}, "/nonexistent/server.log", "", quick(), err) == 0);
    EXPECT(starts_in(counter) == 3);
    EXPECT(err.str().contains("exit code 1") && err.str().contains("starting it again"));
}

void test_a_signal_death_comes_back() {
    TempDir d("supervisor-run");
    const fs::path counter = d.path() / "starts";
    const std::string s = script(d.path(), "server",
                                 "echo x >> " + counter.string() + "\nn=$(wc -l < " + counter.string() +
                                     ")\n[ \"$n\" -ge 2 ] && exit 0\nkill -SEGV $$");
    std::ostringstream err;
    EXPECT(run_supervised({s}, "/nonexistent/server.log", "", quick(), err) == 0 && starts_in(counter) == 2);
    EXPECT(err.str().contains("signal 11"));
}

void test_a_server_that_fails_every_time_is_given_up_on() {
    TempDir d("supervisor-run");
    const fs::path counter = d.path() / "starts", log = d.path() / "server.log";
    const std::string s = script(d.path(), "server",
                                 "echo x >> " + counter.string() + "\necho 'Error: cannot listen on 127.0.0.1:9' >> " +
                                     log.string() + "\nexit 3");
    std::ostringstream err;
    EXPECT(run_supervised({s}, log.string(), "", quick(), err) == 1);
    EXPECT(starts_in(counter) == 3);
    const std::string text = err.str();
    EXPECT(
        text.contains("Error: the server ended 3 times within 30 seconds and is not started again (last end: exit "
                      "code 3; cannot listen on 127.0.0.1:9)"));
    EXPECT(text.contains("Start it with tona start. log: " + tona::install::short_path(log.string())));
    EXPECT(text.rfind("Error:") > text.find("starting it again"));  // the line that says why is the last one
}

// The server gets the read end of the pipe that closes with the supervisor (base/parent_watch.h)
void test_the_server_gets_the_parent_pipe() {
    TempDir d("supervisor-run");
    const fs::path out = d.path() / "fd";
    const std::string s = script(d.path(), "server", "echo \"$TONA_PARENT_PIPE\" > " + out.string());
    std::ostringstream err;
    EXPECT(run_supervised({s}, "/nonexistent/server.log", "", quick(), err) == 0);
    std::ifstream in(out);
    int fd = 0;
    EXPECT((in >> fd) && fd > 2);
}

void test_a_program_that_is_not_there() {
    std::ostringstream err;
    RestartLimits l = quick();
    l.burst = 2;
    EXPECT(run_supervised({"/nonexistent/tona-server"}, "/nonexistent/server.log", "", l, err) ==
           1);  // 127 each time, then the limit
    EXPECT(err.str().contains("exit code 127"));
}

// The stop request of `tona stop` is SIGTERM to the supervisor: the server gets it and the supervisor ends without a
// restart, though the server answers with a failure code
void test_a_stop_is_passed_on_and_not_restarted() {
    TempDir d("supervisor-run");
    const fs::path counter = d.path() / "starts", got = d.path() / "got-term";
    const std::string s = script(d.path(), "server",
                                 "echo x >> " + counter.string() + "\ntrap 'echo t > " + got.string() +
                                     "; exit 1' TERM\nwhile :; do sleep 0.05; done");
    std::ostringstream err;
    std::thread stopper([&] {
        for (int i = 0; i < 100 && starts_in(counter) == 0; i++) std::this_thread::sleep_for(milliseconds(50));
        std::this_thread::sleep_for(milliseconds(300));  // the shell has set its trap
        raise(SIGTERM);
    });
    EXPECT(run_supervised({s}, "/nonexistent/server.log", "", quick(), err) == 0);
    stopper.join();
    EXPECT(starts_in(counter) == 1 && fs::exists(got));
    EXPECT(!err.str().contains("starting it again"));
}

void test_a_stop_in_the_pause_between_two_starts() {
    TempDir d("supervisor-run");
    const fs::path counter = d.path() / "starts";
    const std::string s = script(d.path(), "server", "echo x >> " + counter.string() + "\nexit 1");
    RestartLimits l = quick();
    l.delay = std::chrono::seconds(20);
    std::ostringstream err;
    std::thread stopper([&] {
        for (int i = 0; i < 100 && starts_in(counter) == 0; i++) std::this_thread::sleep_for(milliseconds(50));
        std::this_thread::sleep_for(milliseconds(400));  // in the pause
        raise(SIGTERM);
    });
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT(run_supervised({s}, "/nonexistent/server.log", "", l, err) == 0);
    stopper.join();
    EXPECT(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5) && starts_in(counter) == 1);
}

void test_a_server_that_does_not_stop_is_ended() {
    TempDir d("supervisor-run");
    const fs::path counter = d.path() / "starts";
    const std::string s =
        script(d.path(), "server", "echo x >> " + counter.string() + "\ntrap '' TERM\nwhile :; do sleep 0.05; done");
    std::ostringstream err;
    std::thread stopper([&] {
        for (int i = 0; i < 100 && starts_in(counter) == 0; i++) std::this_thread::sleep_for(milliseconds(50));
        std::this_thread::sleep_for(milliseconds(300));
        raise(SIGTERM);
    });
    EXPECT(run_supervised({s}, "/nonexistent/server.log", "", quick(), err) == 0);
    stopper.join();
    EXPECT(err.str().contains("did not stop"));
}

#endif

}  // namespace

int main() {
    return tona::test::run("supervisor", [] {
        test_numbers_are_the_unit_numbers();
        test_failure_kinds();
        test_crash_restarts_after_the_pause();
        test_a_clean_end_is_not_restarted();
        test_a_stop_is_never_restarted();
        test_a_stop_before_the_start_and_in_the_pause();
        test_a_server_that_ignores_the_stop_is_killed_after_the_grace_time();
        test_a_server_that_fails_at_every_start_gives_up();
        test_a_server_that_ran_long_enough_starts_again_after_the_window();
        test_a_start_that_cannot_run_counts_as_a_failure();
        test_ledger();
#ifndef _WIN32
        test_a_crash_comes_back_and_a_clean_end_stays_ended();
        test_a_signal_death_comes_back();
        test_a_server_that_fails_every_time_is_given_up_on();
        test_the_server_gets_the_parent_pipe();
        test_a_program_that_is_not_there();
        test_a_stop_is_passed_on_and_not_restarted();
        test_a_stop_in_the_pause_between_two_starts();
        test_a_server_that_does_not_stop_is_ended();
#endif
    });
}
