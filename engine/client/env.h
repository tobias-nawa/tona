// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where this installation lives: a checkout (the program built in work/build/engine/, a justfile and engine/ above it,
// settings in work/tona.conf, server through `just`) or a release installation (<root>/versions/<v>/bin/, settings in
// ~/.config/tona/tona.conf (Windows: %LOCALAPPDATA%\\tona\\config), server is the systemd user unit that runs `tona
// start --foreground`). This is the one place of the client that knows the difference.
#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "base/net.h"
#include "core/plan.h"
#include "core/steps.h"

namespace tona::client {

// True when `url` has an http or https scheme and a non-empty host (rejecting userinfo or backslash authority tricks).
bool is_http_url(std::string_view url);

// True when `url` is an http(s) URL whose parsed host is strictly loopback (127.0.0.1, localhost, or [::1]), rejecting
// spoofed hosts like http://127.0.0.1.evil.com or userinfo@host tricks.
bool is_loopback_url(std::string_view url);

struct Env {
    bool release = false;
    bool macos =
        false;  // release on macOS: no systemd; the server is a background process of `tona start --foreground`
    bool windows =
        false;  // release on Windows: the same background process as on macOS, started natively (background.h)
    bool no_systemd = false;  // release on Linux without live `systemd --user` (e.g. default WSL2)
    std::string repo;         // checkout
    std::string root;         // release install root
    std::string conf;         // tona.conf
    std::string models_dir;
    std::string cache_dir;     // release prompt cache folder (empty: <root>/prompt-cache)
    std::string state_dir;     // server pid and log, running port, agent files
    std::string config_error;  // release: a saved setting that was refused (the default is used instead)
    int port = tona::kDefaultPort;
    // Free bytes under a folder; empty: the drive's own figure. A test that downloads sets it so that the product's
    // rule (the download and the kept-free buffer must fit) is checked against a size it controls, not the test
    // drive's.
    std::function<uint64_t(const std::string&)> free_bytes;

    // No service manager: the server is a background process of the user (macOS: through sh, Windows/no-systemd Linux:
    // natively via `start --detach` / `stop --detach`)
    bool background() const { return macos || windows || no_systemd; }
    std::string url() const;  // http://127.0.0.1:<port>
    install::Target target() const;
    // The program the centre runs after it closes (the installer): this program, in a release by the link that follows
    // updates
    std::string launcher() const;
    std::string server_log() const;         // macOS: where the background server writes
    std::string server_restarting() const;  // exists while the supervisor waits to start a crashed server again
    std::string server_pid() const;         // macOS: pid of the server that `tona start` started
    // Shell commands that start and stop the server (TONA_START_CMD overrides the start)
    std::string start_command() const;
    std::string restart_command() const;  // release unit; the start limit is reset first
    std::string stop_command() const;
    // Direct argv for running a checkout `just` recipe without a shell
    std::vector<std::string> just_argv(const std::string& recipe) const;
    // Linux release: a unit written by an older tona holds the settings itself; it is written again in the form that
    // runs `tona start --foreground`, so that `tona use` and the settings take effect. Returns an error text, empty if
    // nothing was needed or it worked.
    std::string refresh_unit() const;

    // From the place of the running program and the settings file
    static Env detect();
    static Env detect_for(const std::string& exe);
    static Env for_checkout(const std::string& repo);
    static Env for_release(const std::string& root);
};

// A saved port change does not reach a server that runs: it keeps the port it started on until the next restart.
// `tona config set port` writes that old port into the state folder; whoever looks for the server (status, doctor, the
// centre) asks following_running_server, which returns `env` with that port when a Tona server still answers there
// and `env` itself otherwise (a stale note is dropped).
void remember_running_port(const Env& env, int port);
Env following_running_server(const Env& env);

// Settings of the installation as the installer reads them (one parser: installer/core/config.h)
install::Settings load_settings(const Env& env);
// Writes all of Settings (a checkout keeps work/tona.conf in the installer's format, a release
// ~/.config/tona/tona.conf; the server reads it at its next start). Returns an error text, empty on success.
std::string save_settings(const Env& env, const install::Settings& s);

// Resolves the local API key file path (TONA_API_KEY_FILE env var -> tona.conf -> config_dir()/api-key).
// Returns empty when disabled via "none" (unless overridden by TONA_NETWORK=1 in tona.conf when env is unset).
std::string resolve_local_api_key_file(const Env& env);

// Resolves and reads the local API key, trimmed of trailing whitespace. Returns empty when disabled or unreadable.
std::string load_local_api_key(const Env& env);

// Returns the API key to send to `url`: attaches the resolved key only when `url` is loopback or when
// TONA_API_KEY_FILE is explicitly set in the environment to a value other than "none".
std::string load_api_key_for_url(const Env& env, const std::string& url);

}  // namespace tona::client
