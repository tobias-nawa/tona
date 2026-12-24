// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Making the new version run: wait until the server is idle, restart it, check that it comes up, and go back to the
// previous version if it does not. No HIP call and nothing blocking on the GPU: the server is only asked over HTTP.
#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "update/layout.h"

namespace tona::update {

struct SwitchConfig {
    std::string status_url = "http://127.0.0.1:8662";
    // Optional Bearer token for authenticated local GET /status probes (LAN mode).
    std::string api_key{};
    // Restarts the server; returns false with a reason. Replaceable so tests never call systemctl.
    std::function<bool(std::string& why)> restart;
    // Whether the server process that the restart started still exists (the unit is active, the pid file's process
    // runs). Empty: unknown. A server that is gone ends the wait at once instead of after ready_seconds.
    std::function<bool()> alive;
    // 17.2 s model load (research/measurements/2026-10-23-pinned-buffers.md) with room for a slow disk
    int ready_seconds = 180;
    int idle_seconds = 3600;  // longest wait for running requests to finish
    int poll_ms = 500;
    const std::atomic<bool>* cancel = nullptr;
    std::function<void(const std::string&)> say;  // progress text for the UI
};

struct SwitchOutcome {
    enum class Kind { Switched, RolledBack, Failed };
    Kind kind = Kind::Failed;
    std::string message;
};

// `systemctl --user restart tona-server`, without a shell
bool restart_with_systemctl(std::string& why);
// `systemctl --user is-active tona-server`: false while the unit failed or waits to restart after a crash
bool systemd_unit_active();
// True when a live `systemd --user` session is available on Linux (/run/systemd/system and user bus reachable).
// Always false on macOS and Windows.
bool systemd_user_available();
// Testable core of systemd_user_available(): checks whether `systemd_dir` exists and either `dbus_addr` is non-empty
// or `<xdg_runtime_dir>/bus` exists.
bool systemd_user_available(const std::filesystem::path& systemd_dir, std::string_view dbus_addr,
                            std::string_view xdg_runtime_dir);

// Runs argv (no shell) and waits at most `seconds`
bool run_command(const std::vector<std::string>& argv, int seconds, std::string& why);

// Resolves `program` to an explicit executable path for Windows CreateProcessA lpApplicationName without searching
// the current working directory (CWE-427). Bare names check `system_dir` first, then rooted absolute entries in
// semicolon-delimited `path_env` (skipping "." and relative paths). Returns empty string if unresolved.
std::string resolve_win_executable(std::string_view program, std::string_view system_dir, std::string_view path_env);

// After install_release: restart onto `current`; if the new version is not ready in time, point `current` back at
// `previous`, restart again and report RolledBack.
SwitchOutcome switch_to_current(const Layout& layout, const SwitchConfig& cfg);

// The user's way back: swap current and previous, restart. Kind::Switched if the older version came up.
SwitchOutcome roll_back_to_previous(const Layout& layout, const SwitchConfig& cfg);

// True when a GET /health response status and JSON body match tona-server's /health schema.
bool is_tona_health_response(int status, const std::string& body);

// /status (or /health fallback) answers as tona-server (ready or not), or a listener accepts and does not answer in
// time
bool server_answers(const std::string& status_url, const std::string& api_key = "");
// /status says no request is running (or nothing listens); false for a server that accepts and does not answer
bool server_is_idle(const std::string& status_url, const std::string& api_key = "");
// /status says the engine is loaded and has no load error
bool server_is_ready(const std::string& status_url, const std::string& api_key = "");

}  // namespace tona::update
