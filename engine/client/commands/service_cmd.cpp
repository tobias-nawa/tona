// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/service_cmd.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <sstream>
#include <thread>
#include <vector>

#include "base/env.h"
#include "client/background.h"
#include "client/commands/commands.h"
#include "client/commands/help.h"
#include "client/server_log.h"
#include "client/views/term.h"
#include "core/catalog.h"
#include "core/policy/use_policy.h"
#include "core/service/autostart.h"
#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

// Runs a shell command and relays its output; the exit status of the command is the result
int relay(const std::string& cmd, std::ostream& out) {
    return install::run(cmd, [&out](const std::string& line) { out << line << "\n"; }).status == 0 ? 0 : 1;
}

// Runs an executable directly without a shell and relays its output; the exit status is the result
int relay_process(const std::vector<std::string>& argv, std::ostream& out) {
    return install::run_process(argv, [&out](const std::string& line) { out << line << "\n"; }).status == 0 ? 0 : 1;
}

int relay_checkout_start(const Env& env, std::ostream& out) {
    if (const char* custom = tona::env::text("TONA_START_CMD")) return relay(custom, out);
    return relay_process(env.just_argv("start"), out);
}

// The last non-empty line the server wrote to its log: why it ended (no model configured, a port in use)
std::string last_log_line(const std::string& log_path) {
    // Only the tail: a long-running server's log can be large
    std::ifstream file(log_path, std::ios::binary | std::ios::ate);
    constexpr std::streamoff kTail = 8192;
    const std::streamoff size = file ? static_cast<std::streamoff>(file.tellg()) : 0;
    file.seekg(size > kTail ? size - kTail : 0);
    std::ostringstream tail;
    tail << file.rdbuf();
    std::istringstream in(tail.str());
    std::string line, last;
    while (std::getline(in, line)) {
        const std::string clean = top::sanitize_terminal_text(install::trim(line));
        if (!install::trim(clean).empty()) last = clean;
    }
    return last;
}

bool wait_for_pid_file(const Env& env) {
    std::error_code ec;
    for (int i = 0; i < 30; ++i) {
        if (fs::exists(env.server_pid(), ec)) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

std::string start_policy_error(const Env& env) {
    const install::Settings s = load_settings(env);
    if (s.model.empty() || install::is_side_model(s.model)) return {};
    const install::CatalogEntry* e = install::find_entry(s.model);
    if (!e) return {};
    const std::string& models_dir = s.models_dir.empty() ? env.models_dir : s.models_dir;
    return install::start_gate(*e, install::use_policy_of(*e), models_dir);
}

StartWatch g_watch;

ServerView ask_status(const Env& env) {
    if (g_watch.status) return g_watch.status(env);
    return fetch_server_view(env.url(), load_local_api_key(env));
}

// The process (background server) or the unit (service manager) is gone; a custom start command has neither to ask
bool server_ended(const Env& env) {
    if (g_watch.ended) return g_watch.ended(env);
    if (tona::env::text("TONA_START_CMD")) return false;
    if (env.background()) {
        const PidState state = server_pid_state(env, g_watch.wait);  // one look: see server_pid_state
        return state == PidState::Absent || state == PidState::Gone || server_restarting(env);
    }
    if (!install::which("systemctl")) return false;
    // Type=simple: the unit is active while the server runs; "activating" is the wait before the automatic restart
    const std::string state = install::trim(install::run("systemctl --user is-active tona-server 2>/dev/null").out);
    return !state.empty() && state != "active";
}

struct StartResult {
    bool failed = false;
    bool loading = true;  // the server is up or alive, the model is not loaded yet
    std::string why;      // the error line of a failed start, when there is one
};

// Watches the start for at most `wait`: over at once when the model is loaded (good) or the server reports its load
// error or its process is gone (failed). A server that answers "loading" is watched to the end of the wait, because
// a file that cannot be read fails in that time; one that still loads or lives then counts as good, its progress is
// `tona status`
StartResult watch_start(const Env& env) {
    for (auto waited = std::chrono::milliseconds(0);; waited += g_watch.step) {
        const ServerView v = ask_status(env);
        if (v.up && !v.error.empty()) {
            const std::string logged = last_start_error(env);
            return {true, false, logged.empty() ? v.error : logged};
        }
        if (v.up && (v.ready || v.unloaded)) return {false, false, {}};
        if (!v.up && server_ended(env)) {
            std::string why = last_start_error(env);
            if (why.empty() && env.background()) why = last_log_line(env.server_log());
            return {true, false, why};
        }
        if (waited >= g_watch.wait) return {};
        std::this_thread::sleep_for(g_watch.step);
    }
}

// The line after a start command that went well: only what is known
int report_start(const Env& env, std::ostream& out) {
    const StartResult r = watch_start(env);
    const std::string log =
        env.background() ? install::native_path(env.server_log()) : std::string("journalctl --user -u tona-server -f");
    if (r.failed) {
        out << "the server did not start\n";
        if (!r.why.empty()) out << r.why << "\n";
        out << "log: " << log << "\n";
        return 1;
    }
    out << "started on port " << env.port;
    if (r.loading) out << "; the model is loading (progress: tona status, log: " << log << ")";
    out << "\n";
    return 0;
}

// On macOS the start command itself says "already running" when the pid file names a live server; "started" after it
// would claim a start that did not happen
int start_release(const Env& env, std::ostream& out) {
    if (const std::string err = start_policy_error(env); !err.empty()) return out << err << "\n", 1;
    if (const std::string err = env.refresh_unit(); !err.empty()) return out << err << "\n", 1;
    bool running = false;
    if (env.windows && !tona::env::text("TONA_START_CMD")) {
        std::ostringstream bg;
        const int rc = start_background(env, bg);
        const std::string text = bg.str();
        out << text;
        if (rc != 0) return 1;
        running = text.contains("already running");
    } else {
        const auto line = [&](const std::string& l) {
            out << l << "\n";
            running = running || l == "already running";
        };
        if (install::run(env.start_command(), line).status != 0) return 1;
    }
    if (running) return 0;
    // The started program writes the pid file itself; `tona stop` right after this command needs it
    if (env.background() && !env.windows && !tona::env::text("TONA_START_CMD") && !wait_for_pid_file(env)) {
        out << "the server did not start (no " << env.server_pid() << " after 3 s); see " << env.server_log() << "\n";
        if (const std::string why = last_log_line(env.server_log()); !why.empty()) out << why << "\n";
        return 1;
    }
    return report_start(env, out);
}

// Runs the stop command; `idle` is set when it said that nothing was running
int stop_release(const Env& env, std::ostream& out, bool& idle) {
    if (env.windows) {
        std::ostringstream bg;
        const int rc = stop_background(env, bg);
        const std::string text = bg.str();
        out << text;
        idle = text.contains("not running");
        return rc == 0 ? 0 : 1;
    }
    const auto line = [&](const std::string& l) {
        out << l << "\n";
        idle = idle || l == "not running";
    };
    return install::run(env.stop_command(), line).status == 0 ? 0 : 1;
}

int run_release(const Env& env, const std::string& action, std::ostream& out) {
    if (action == "start") return start_release(env, out);
    if (action == "restart" && !env.background()) {
        if (const std::string err = start_policy_error(env); !err.empty()) return out << err << "\n", 1;
        if (const std::string err = env.refresh_unit(); !err.empty()) return out << err << "\n", 1;
        return relay(env.restart_command(), out) != 0 ? 1 : report_start(env, out);
    }
    if (action == "stop") {
        bool idle = false;
        const int rc = stop_release(env, out, idle);
        if (rc == 0 && !idle) out << "stopped\n";
        return rc;
    }
    if (const std::string err = start_policy_error(env); !err.empty()) return out << err << "\n", 1;
    bool idle = false;  // nothing of ours running is fine before a restart
    if (const int rc = stop_release(env, out, idle); rc != 0) return rc;
    return start_release(env, out);
}

}  // namespace

StartWatch& start_watch() { return g_watch; }

int report_server_start(const Env& env, std::ostream& out) { return report_start(env, out); }

bool is_service_command(const std::string& word) { return word == "start" || word == "stop" || word == "restart"; }

int run_autostart_command(const Env& env, const std::string& arg, std::ostream& out, std::ostream& err) {
    if (!env.release) {
        err << "tona: autostart is for a release installation; a checkout sets it up with tona setup\n";
        return 2;
    }
    if (arg == "status") {
        out << (install::autostart_on(env.macos) ? "on: the server starts at login\n"
                                                 : "off: the server starts with tona start\n");
        return 0;
    }
    if (arg != "on" && arg != "off") {
        return usage_error(err, "autostart", "expected on, off or status");
    }
    const auto emit = [&out](const std::string& l) { out << l << "\n"; };
    const std::string error = install::set_autostart(env.macos, env.root, arg == "on", false, emit);
    if (!error.empty()) {
        err << "tona: " << error << "\n";
        return 1;
    }
    if (arg == "on" && install::agent_binary_present(env.root) && !install::agent_autostart_on(env.macos)) {
        if (const std::string agent_err = install::set_agent_autostart(env.macos, env.root, true, false, emit);
            !agent_err.empty()) {
            err << "tona: " << agent_err << "\n";
            return 1;
        }
    }
    out << (arg == "on"
                ? "on: the server starts at the next login (now: tona start)\n"
                : "off: the server no longer starts at login (a running server keeps running until tona stop)\n");
    return 0;
}

std::string layout_error(const Env& env) {
    std::error_code ec;
    if (!env.release) return {};
    if (!fs::is_directory(fs::path(env.root) / "versions", ec))
        return "neither a checkout nor a release installation (no justfile and engine/ above the program, no versions/ "
               "in " +
               install::native_path(env.root) + "); run tona setup";
    if (!fs::exists(fs::path(env.root) / "current", ec))
        return "no version is installed in " + install::native_path(env.root) + "; run tona setup";
    return {};
}

std::string service_usage(const std::string& action) {
    // The usage names only what the command accepts; `start --foreground` is the server itself (the unit runs it)
    return "usage: tona " + action + (action == "start" ? " [--foreground]" : "") + "\n" +
           (action == "start"  ? "Starts the server in the background.\n"
            : action == "stop" ? "Stops the server and frees its memory.\n"
                               : "Stops the server and starts it again.\n") +
           "Example: tona " + action + "\n";
}

int run_service_args(const Env& env, const std::string& action, const std::vector<std::string>& args, std::ostream& out,
                     std::ostream& err) {
    if (args.empty()) return run_service_command(env, action, out);
    const std::string usage = service_usage(action);
    if (args.size() == 1 && (args[0] == "--help" || args[0] == "-h")) return out << usage, kExitOk;
    err << "tona: unexpected argument '" << top::sanitize_terminal_text(args[0]) << "' for tona " << action << "\n"
        << usage;
    return kExitUsage;
}

int run_service_command(const Env& env, const std::string& action, std::ostream& out) {
    if (env.release) return run_release(env, action, out);
    if (action == "start" || action == "restart") {
        if (const std::string err = start_policy_error(env); !err.empty()) return out << err << "\n", 1;
    }
    // `just start` builds first and writes the unit of the checkout; its own messages are the output
    if (action == "restart") return relay_process(env.just_argv("stop"), out) != 0 ? 1 : relay_checkout_start(env, out);
    if (action == "start") return relay_checkout_start(env, out);
    return relay_process(env.just_argv(action), out);
}

}  // namespace tona::client
