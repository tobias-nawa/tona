// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona app [args...]`: launch `tona-app` in a native OS WebView window by default, or in the browser (`--browser`).
#pragma once

#include <cstdio>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "client/env.h"
#include "client/views/server_view.h"
#include "client/window/window.h"

namespace tona::client {

struct AppRuntime {
    window::DisplayEnv display = window::current_display_env();
    std::function<window::Result(const window::Spec&, std::string&)> open_window = window::open_native;
    std::function<bool(const std::string&)> open_browser{};
    std::function<void(const Env&)> on_window_closed{};
    int stop_timeout_ms = 5000;
};

// Decide whether closing the native `tona app` window should stop `tona-server`.
// Respects TONA_CLOSE=keep, keeps the server up while a coding agent holds a lease, and skips when down or busy.
bool should_stop_server_on_app_close(std::string_view close_policy, bool has_live_agent, const ServerView& status);

// Stop `tona-server` quietly after the native `tona app` window closes when policy and live state allow it.
void stop_server_on_app_close(const Env& env);

// Locate the `tona-app` binary: sibling of `self_exe`, else `<root>/current/bin/tona-app` (release) or
// `<repo>/work/build/app/tona-app` (checkout). Returns nullopt when not found.
std::optional<std::filesystem::path> find_app_binary(const Env& env, const std::filesystem::path& self_exe);

// Prepare arguments for `tona-app` for a specific launch mode. When `engine_url` is non-empty and the user did not
// pass `--engine` / `-engine`, forwards `--engine <engine_url>` for engine-backed launch modes.
std::vector<std::string> build_app_args(const std::vector<std::string>& args, window::LaunchMode mode,
                                        std::string_view engine_url = {});

// Prepare browser/passthrough arguments for `tona-app` (defaults to `--open` unless `--no-open`, `url`, or `--help`).
std::vector<std::string> build_app_args(const std::vector<std::string>& args);

// Find and run `tona-app` with `args` (everything after `app`), using default platform window/browser behavior.
int run_app_command(const Env& env, const std::vector<std::string>& args, std::ostream& err,
                    const std::filesystem::path& self_exe = {});

// Same as run_app_command with injectable display, window, and browser hooks for tests.
int run_app_command_with(const Env& env, const std::vector<std::string>& args, std::ostream& err,
                         const std::filesystem::path& self_exe, const AppRuntime& runtime);

namespace detail {

// Forward a stdout line from `tona-app` to `out`, skipping any `Sign in:` line so the master token is never echoed,
// and flushing `out`. Returns true when the line was written.
bool forward_non_signin_line(std::string_view line, std::FILE* out);

// Drain complete lines from `stream`, forwarding all non-`Sign in:` lines to `out` so lines longer than the read
// buffer never leak the tail of a `Sign in:` line.
void drain_stream_lines(std::FILE* stream, std::FILE* out);

}  // namespace detail

}  // namespace tona::client
