// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/background.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <thread>

#include "client/commands/service_cmd.h"
#include "client/server_log.h"
#include "core/release/release_steps.h"
#include "core/service/port.h"
#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

constexpr int kStartWaitMs = 1000, kStopWaitMs = 30000, kGoneWaitMs = 15000, kLogWaitMs = 500;

uint32_t read_pid(const Env& env) {
    const std::string text = install::trim(install::read_file(env.server_pid()));
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos || text.size() > 9) return 0;
    return static_cast<uint32_t>(std::stoul(text));
}

// The pid of a live tona or tona-server named by the pid file, else 0
uint32_t live_pid(const Env& env) {
    const uint32_t pid = read_pid(env);
    return pid && install::process_alive(pid) && is_our_process_name(install::process_name(pid)) ? pid : 0;
}

// A server that cannot start (no model file, a port in use) ends within moments: say so now, not at the first request
bool survives_start(uint32_t pid) {
    for (int waited = 0; waited < background_start_wait_ms(); waited += 50) {
        if (!install::process_alive(pid)) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return true;
}

// The server is the child of the process that was ended and goes with it a moment later; `tona stop` returns when it is
// gone, so that the next `tona status` or `tona start` does not meet a dying server
void wait_for_server_gone(const Env& env) {
    // A server that ends stops answering before its port closes: Silent counts as still there
    const auto there = [&] {
        const install::PortState s = install::probe_port(env.port);
        return s == install::PortState::Ours || s == install::PortState::Silent;
    };
    for (int waited = 0; waited < kGoneWaitMs && there(); waited += 100)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
}

// Why the server that just ended did not start: the error line of its log, else the last line. The process can be gone
// a moment before its last words reach the log file, so the log gets a short time
std::string why_not_started(const Env& env) {
    for (int waited = 0; waited < kLogWaitMs; waited += 50) {
        if (std::string why = last_start_error(env); !why.empty()) return why;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    const std::vector<std::string> lines = read_log_file(env.server_log(), 1);
    return lines.empty() ? std::string{} : lines.back();
}

}  // namespace

int& background_start_wait_ms() {
    static int ms = kStartWaitMs;
    return ms;
}

PidState server_pid_state(const Env& env, std::chrono::milliseconds max_age) {
    std::error_code ec;
    if (!fs::exists(env.server_pid(), ec)) return PidState::Absent;
    // One read decides everything: a server rewrites the file (truncate, then write the pid), and two separate looks
    // could see "empty" first and "written" second, which would count a live server as gone
    // A read that meets a truncation in progress can return zero bytes in place of the old text (seen on Linux):
    // like an empty file, that is a file being written
    std::string text = install::read_file(env.server_pid());
    std::erase(text, '\0');
    text = install::trim(text);
    if (text.empty()) {
        const auto written = fs::last_write_time(env.server_pid(), ec);
        return !ec && fs::file_time_type::clock::now() - written <= max_age ? PidState::BeingWritten : PidState::Gone;
    }
    if (text.find_first_not_of("0123456789") != std::string::npos || text.size() > 9) return PidState::Gone;
    const auto pid = static_cast<uint32_t>(std::stoul(text));
    return pid && install::process_alive(pid) && is_our_process_name(install::process_name(pid)) ? PidState::Alive
                                                                                                 : PidState::Gone;
}

bool server_restarting(const Env& env) {
    std::error_code ec;
    return env.background() && fs::exists(env.server_restarting(), ec);
}

bool server_ended_without_stop(const Env& env) {
    return env.background() && server_pid_state(env, kStartWatchWait) == PidState::Gone;
}

bool is_our_process_name(const std::string& name) {
    return name == "tona" || name == "tona.exe" || name == "tona-server" || name == "tona-server.exe";
}

int start_background(const Env& env, std::ostream& out) {
    std::error_code ec;
    if (const uint32_t running = live_pid(env)) {
        if (!server_restarting(env)) return out << "already running\n", 0;
        // The supervisor waits to start a crashed server again: this start is the start it would make
        (void)install::terminate_process(running, kStopWaitMs);
        fs::remove(env.server_restarting(), ec);
    }
    fs::create_directories(env.state_dir, ec);
    fs::remove(env.server_pid(), ec);  // a pid left over from before a reboot
    const uint32_t pid = install::spawn_detached({env.launcher(), "start", "--foreground"},
                                                 {{"TONA_INSTALL_DIR", env.root}}, env.server_log());
    if (!pid) return out << "the server did not start (cannot run " << env.launcher() << ")\n", 1;
    // The foreground process writes the same number; both through a rename, so a reader never sees half a file
    (void)install::write_atomic(env.server_pid(), std::to_string(pid) + "\n", 0644);
    if (!survives_start(pid)) {
        fs::remove(env.server_pid(), ec);
        out << "the server did not start; see " << install::native_path(env.server_log()) << "\n";
        if (const std::string why = why_not_started(env); !why.empty()) out << why << "\n";
        return 1;
    }
    return 0;
}

int stop_background(const Env& env, std::ostream& out) {
    const uint32_t pid = live_pid(env);
    std::error_code ec;
    if (!pid) return fs::remove(env.server_pid(), ec), out << "not running\n", 0;
    if (!install::terminate_process(pid, kStopWaitMs)) return out << "could not end process " << pid << "\n", 1;
    fs::remove(env.server_pid(), ec);
    wait_for_server_gone(env);
    return 0;
}

}  // namespace tona::client
