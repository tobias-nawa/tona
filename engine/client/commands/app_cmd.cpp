// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/app_cmd.h"

#include <ostream>
#include <sstream>
#include <string_view>

#include "base/env.h"
#include "client/agents/agent_lease.h"
#include "client/commands/app_cmd_proc.h"
#include "client/commands/commands.h"
#include "client/commands/service_cmd.h"
#include "core/config.h"
#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

bool is_open_flag(std::string_view arg) {
    return arg == "--open" || arg == "-open" || arg.starts_with("--open=") || arg.starts_with("-open=");
}

bool is_no_open_flag(std::string_view arg) { return arg == "--no-open" || arg == "-no-open"; }

bool is_browser_flag(std::string_view arg) { return arg == "--browser" || arg == "-browser"; }

bool is_print_url_flag(std::string_view arg) {
    return arg == "--print-url" || arg == "-print-url" || arg.starts_with("--print-url=") ||
           arg.starts_with("-print-url=");
}

bool is_engine_flag(std::string_view arg) {
    return arg == "--engine" || arg == "-engine" || arg.starts_with("--engine=") || arg.starts_with("-engine=");
}

bool skip_for_mode(std::string_view arg, window::LaunchMode mode) {
    return is_no_open_flag(arg) || is_browser_flag(arg) || (mode == window::LaunchMode::Native && is_open_flag(arg));
}

std::string read_close_policy(const Env& env) {
    if (const char* v = tona::env::text("TONA_CLOSE"); v != nullptr && v[0] != '\0') return v;
    const install::Values values = install::read_values(env.conf);
    if (const auto it = values.find("TONA_CLOSE"); it != values.end() && !it->second.empty()) return it->second;
    return "ask";
}

}  // namespace

bool should_stop_server_on_app_close(std::string_view close_policy, bool has_live_agent, const ServerView& status) {
    if (close_policy == "keep" || has_live_agent || !status.up) return false;
    if (status.conversation_count() > 0 || status.queue > 0 || !status.running.empty()) return false;
    return true;
}

void stop_server_on_app_close(const Env& env) {
    const std::string policy = read_close_policy(env);
    if (policy == "keep") return;
    const bool live_agent = has_live_coding_agent(env.state_dir);
    if (live_agent) return;
    const Env running = following_running_server(env);
    const ServerView status = fetch_server_view(running.url(), load_local_api_key(running));
    if (!should_stop_server_on_app_close(policy, live_agent, status)) return;
    std::ostringstream silent_out;
    (void)run_service_command(env, "stop", silent_out);
}

std::optional<fs::path> find_app_binary(const Env& env, const fs::path& self_exe) {
    const std::string app_name = install::exe_name("tona-app");
    std::error_code ec;
    if (!self_exe.empty() && !self_exe.parent_path().empty()) {
        fs::path sibling = self_exe.parent_path() / app_name;
        if (fs::is_regular_file(sibling, ec)) return sibling;
    }
    if (env.release) {
        if (!env.root.empty()) {
            fs::path installed = fs::path(env.root) / "current" / "bin" / app_name;
            if (fs::is_regular_file(installed, ec)) return installed;
        }
        return std::nullopt;
    }
    const std::string& base = !env.repo.empty() ? env.repo : env.root;
    if (!base.empty()) {
        fs::path built = fs::path(base) / "work" / "build" / "app" / app_name;
        if (fs::is_regular_file(built, ec)) return built;
    }
    return std::nullopt;
}

std::vector<std::string> build_app_args(const std::vector<std::string>& args, window::LaunchMode mode,
                                        std::string_view engine_url) {
    if (mode == window::LaunchMode::UrlOnly || mode == window::LaunchMode::Passthrough) return args;
    std::vector<std::string> forwarded;
    forwarded.reserve(args.size() + 3);
    bool has_open = false;
    bool has_print_url = false;
    bool has_engine = false;
    for (const std::string& arg : args) {
        if (skip_for_mode(arg, mode)) continue;
        has_open = has_open || is_open_flag(arg);
        has_print_url = has_print_url || is_print_url_flag(arg);
        has_engine = has_engine || is_engine_flag(arg);
        forwarded.push_back(arg);
    }
    if (!engine_url.empty() && !has_engine) forwarded.insert(forwarded.begin(), {"--engine", std::string(engine_url)});
    if (mode == window::LaunchMode::Browser && !has_open) forwarded.insert(forwarded.begin(), "--open");
    if (mode == window::LaunchMode::Native && !has_print_url) forwarded.insert(forwarded.begin(), "--print-url");
    return forwarded;
}

std::vector<std::string> build_app_args(const std::vector<std::string>& args) {
    const window::DisplayEnv headless_linux{.is_linux = true};
    return build_app_args(args, window::select_launch_mode(args, headless_linux));
}

int run_app_command_with(const Env& env, const std::vector<std::string>& args, std::ostream& err,
                         const fs::path& self_exe, const AppRuntime& runtime) {
    const fs::path exe = self_exe.empty() ? fs::path(install::self_exe()) : self_exe;
    const std::optional<fs::path> binary = find_app_binary(env, exe);
    if (!binary) {
        if (env.release) {
            err << "tona: tona-app not found next to tona; reinstall or run tona update\n";
        } else {
            err << "tona: tona-app is not built yet; run just app\n";
        }
        return 1;
    }
    const window::LaunchMode mode = window::select_launch_mode(args, runtime.display);
    const std::string engine_url = (env.port > 0 && env.port != tona::kDefaultPort) ? env.url() : std::string{};
    const std::vector<std::string> forwarded = build_app_args(args, mode, engine_url);
    if (mode == window::LaunchMode::Native) {
        bool closed = false;
#ifdef _WIN32
        const int code = detail::run_native_win32(*binary, forwarded, err, runtime, closed);
#else
        const int code = detail::run_native_posix(*binary, forwarded, err, runtime, closed);
#endif
        if (closed && code == 0 && runtime.on_window_closed) runtime.on_window_closed(env);
        return code;
    }
#ifdef _WIN32
    return detail::spawn_app_win32(*binary, forwarded, err);
#else
    return detail::spawn_app_posix(*binary, forwarded, err);
#endif
}

int run_app_command(const Env& env, const std::vector<std::string>& args, std::ostream& err, const fs::path& self_exe) {
    AppRuntime rt;
    rt.on_window_closed = stop_server_on_app_close;
    return run_app_command_with(env, args, err, self_exe, rt);
}

namespace detail {

bool forward_non_signin_line(std::string_view line, std::FILE* out) {
    if (line.empty() || out == nullptr || line.starts_with("Sign in:")) return false;
    std::fwrite(line.data(), 1, line.size(), out);
    std::fflush(out);
    return true;
}

void drain_stream_lines(std::FILE* stream, std::FILE* out) {
    if (stream == nullptr) return;
    std::string line;
    char buf[1024];
    while (std::fgets(buf, sizeof buf, stream) != nullptr) {
        line.append(buf);
        if (!line.empty() && line.back() == '\n') {
            forward_non_signin_line(line, out);
            line.clear();
        }
    }
    forward_non_signin_line(line, out);
}

}  // namespace detail

}  // namespace tona::client
