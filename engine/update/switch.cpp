// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "update/switch.h"

#ifndef _WIN32
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <thread>

#include "base/io/httplib_include.h"
#include "third_party/nlohmann/json.hpp"
#include "update/activate.h"

#ifndef _WIN32
extern char** environ;
#endif

namespace tona::update {

namespace {

using Clock = std::chrono::steady_clock;
using nlohmann::json;
using Kind = SwitchOutcome::Kind;

httplib::Headers auth_headers(const std::string& api_key) {
    return api_key.empty() ? httplib::Headers{} : httplib::Headers{{"Authorization", "Bearer " + api_key}};
}

bool has_str(const json& j, const char* key) { return j.contains(key) && j[key].is_string(); }
bool has_num(const json& j, const char* key) { return j.contains(key) && j[key].is_number(); }

bool is_loading_gate_error(const json& j) {
    if (!j.contains("error") || !j["error"].is_object()) return false;
    const json& err = j["error"];
    return has_str(err, "message") && err["message"].get<std::string>().contains("tona-server");
}

bool is_health_200(const json& j, const std::string& st, bool has_model_state) {
    if (st != "ok" && st != "idle") return false;
    return has_model_state || has_num(j, "n_ctx");
}

bool is_health_503(const json& j, const std::string& st, bool has_model_state) {
    if (st != "loading" && st != "unloading") return false;
    return has_model_state || is_loading_gate_error(j);
}

// `silent`, when given, is set when the server accepted the connection and did not answer in time: it is busy, which
// is not the same as nothing listening
// Windows reports a refused local connection after about 2 s (SYN retries): a shorter limit would turn every stopped
// server into a timeout, which is what a listener with a full accept queue (busy) gives
#ifdef _WIN32
constexpr int kConnectS = 4;
#else
constexpr int kConnectS = 2;
#endif

bool is_silent(httplib::Error e) { return e == httplib::Error::Read || e == httplib::Error::ConnectionTimeout; }

std::optional<json> read_status(const std::string& url, const std::string& api_key, bool* silent = nullptr) {
    httplib::Client cli(url);
    cli.set_connection_timeout(kConnectS, 0);
    cli.set_read_timeout(3, 0);
    const auto res = cli.Get("/status", auth_headers(api_key));
    if (silent) *silent = !res && is_silent(res.error());
    if (!res || res->status != 200) return std::nullopt;
    json j = json::parse(res->body, nullptr, false);
    if (!j.is_object()) return std::nullopt;
    return j;
}

bool cancelled(const SwitchConfig& cfg) { return cfg.cancel && cfg.cancel->load(); }

void say(const SwitchConfig& cfg, const std::string& text) {
    if (cfg.say) cfg.say(text);
}

bool wait_for(const SwitchConfig& cfg, int seconds, const std::function<bool()>& done) {
    const auto end = Clock::now() + std::chrono::seconds(seconds);
    while (!done()) {
        if (cancelled(cfg) || Clock::now() >= end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(cfg.poll_ms));
    }
    return true;
}

bool restart(const SwitchConfig& cfg, std::string& why) {
    return cfg.restart ? cfg.restart(why) : restart_with_systemctl(why);
}

// Restart and wait until the server is ready, or until its process is gone: a server that exited will not become
// ready, and the user should not wait out the whole load time to hear it
bool restart_and_wait(const SwitchConfig& cfg, std::string& why) {
    if (!restart(cfg, why)) return false;
    bool exited = false;
    const bool done = wait_for(cfg, cfg.ready_seconds, [&] {
        if (server_is_ready(cfg.status_url, cfg.api_key)) return true;
        exited = cfg.alive && !cfg.alive();
        return exited;
    });
    if (done && !exited) return true;
    why = exited ? "the new server exited" : "the server did not become ready in time";
    return false;
}

bool is_ascii_alpha(char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }

// Rooted absolute path check that rejects drive-relative ("C:foo", "\foo") and CWD-relative (".", "sub/foo") paths.
bool is_rooted_abs_path(std::string_view p) {
    if (p.size() >= 3 && is_ascii_alpha(p[0]) && p[1] == ':' && (p[2] == '\\' || p[2] == '/')) return true;
    if (p.size() >= 2 && ((p[0] == '\\' && p[1] == '\\') || (p[0] == '/' && p[1] == '/'))) return true;
#ifndef _WIN32
    return !p.empty() && p[0] == '/';
#else
    return false;
#endif
}

std::string probe_exe_file(const std::filesystem::path& cand) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(cand, ec)) return cand.string();
    if (cand.extension().empty()) {
        std::filesystem::path with_exe = cand;
        with_exe += ".exe";
        if (std::filesystem::is_regular_file(with_exe, ec)) return with_exe.string();
    }
    return {};
}

std::string_view unquote_path_entry(std::string_view seg) {
    if (seg.size() >= 2 && seg.front() == '"' && seg.back() == '"') return seg.substr(1, seg.size() - 2);
    return seg;
}

std::string search_win_path_env(std::string_view program, std::string_view path_env) {
    size_t pos = 0;
    while (pos <= path_env.size()) {
        const size_t sep = path_env.find(';', pos);
        const std::string_view raw =
            sep == std::string_view::npos ? path_env.substr(pos) : path_env.substr(pos, sep - pos);
        const std::string_view seg = unquote_path_entry(raw);
        if (is_rooted_abs_path(seg)) {
            if (std::string hit = probe_exe_file(std::filesystem::path(seg) / program); !hit.empty()) return hit;
        }
        if (sep == std::string_view::npos) break;
        pos = sep + 1;
    }
    return {};
}

}  // namespace

std::string resolve_win_executable(std::string_view program, std::string_view system_dir, std::string_view path_env) {
    if (program.empty() || program.contains('\0')) return {};
    if (program.find_first_of("/\\:") != std::string_view::npos) {
        return is_rooted_abs_path(program) ? probe_exe_file(std::filesystem::path(program)) : std::string();
    }
    if (program == "." || program == "..") return {};
    if (is_rooted_abs_path(system_dir)) {
        if (std::string hit = probe_exe_file(std::filesystem::path(system_dir) / program); !hit.empty()) return hit;
    }
    return search_win_path_env(program, path_env);
}

bool is_tona_health_response(int status, const std::string& body) {
    if (status != 200 && status != 503) return false;
    const json j = json::parse(body, nullptr, false);
    if (!j.is_object() || !has_str(j, "status")) return false;
    const std::string st = j["status"].get<std::string>();
    const bool has_model_state = has_str(j, "state") && has_str(j, "model");
    return status == 200 ? is_health_200(j, st, has_model_state) : is_health_503(j, st, has_model_state);
}

bool server_answers(const std::string& status_url, const std::string& api_key) {
    httplib::Client cli(status_url);
    cli.set_connection_timeout(kConnectS, 0);
    cli.set_read_timeout(3, 0);
    const httplib::Headers headers = auth_headers(api_key);
    const auto res = cli.Get("/status", headers);
    // A listener that accepts and does not answer still holds the address (busy or loading): it counts as there
    if (!res) return is_silent(res.error());
    if (res->status == 200 && json::parse(res->body, nullptr, false).is_object()) return true;
    const auto health = cli.Get("/health", headers);
    return health && is_tona_health_response(health->status, health->body);
}

bool server_is_ready(const std::string& status_url, const std::string& api_key) {
    const auto j = read_status(status_url, api_key);
    return j && j->value("ready", false) && !j->contains("error");
}

bool server_is_idle(const std::string& status_url, const std::string& api_key) {
    bool silent = false;
    const auto j = read_status(status_url, api_key, &silent);
    if (silent) return false;                          // busy: a restart would cut its work
    if (!j || !j->value("ready", false)) return true;  // nothing to interrupt
    const json engine = j->value("engine", json::object());
    const bool no_active = !engine.contains("active") || !engine["active"].is_array() || engine["active"].empty();
    return engine.value("state", "idle") == "idle" && engine.value("queue", 0) == 0 && no_active;
}

#ifndef _WIN32
bool run_command(const std::vector<std::string>& argv, int seconds, std::string& why) {
    std::vector<char*> args;
    args.reserve(argv.size() + 1);
    for (const std::string& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    pid_t pid = 0;
    if (posix_spawnp(&pid, args[0], nullptr, nullptr, args.data(), environ) != 0) {
        why = "cannot start " + argv[0];
        return false;
    }
    const auto end = Clock::now() + std::chrono::seconds(seconds);
    int status = 0;
    while (waitpid(pid, &status, WNOHANG) == 0) {
        if (Clock::now() >= end) {
            kill(pid, SIGKILL);
            waitpid(pid, &status, 0);
            why = argv[0] + " timed out";
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) return true;
    why = argv[0] + " failed";
    return false;
}
#endif

bool restart_with_systemctl(std::string& why) {
    // Several restarts in a row (update, rollback, fallback) hit the unit's start limit; the result does not matter
    std::string ignored;
    run_command({"systemctl", "--user", "reset-failed", "tona-server"}, 10, ignored);
    return run_command({"systemctl", "--user", "restart", "tona-server"}, 120, why);
}

bool systemd_unit_active() {
    std::string why;
    return run_command({"systemctl", "--user", "is-active", "--quiet", "tona-server"}, 10, why);
}

bool systemd_user_available(const std::filesystem::path& systemd_dir, std::string_view dbus_addr,
                            std::string_view xdg_runtime_dir) {
    std::error_code ec;
    if (systemd_dir.empty() || !std::filesystem::is_directory(systemd_dir, ec)) return false;
    if (!dbus_addr.empty()) return true;
    return !xdg_runtime_dir.empty() && std::filesystem::exists(std::filesystem::path(xdg_runtime_dir) / "bus", ec);
}

bool systemd_user_available() {
#if defined(__linux__)
    const char* dbus = std::getenv("DBUS_SESSION_BUS_ADDRESS");
    const char* xdg = std::getenv("XDG_RUNTIME_DIR");
    return systemd_user_available("/run/systemd/system", dbus ? dbus : "", xdg ? xdg : "");
#else
    return false;
#endif
}

SwitchOutcome switch_to_current(const Layout& layout, const SwitchConfig& cfg) {
    say(cfg, "Waiting for running requests to finish");
    if (!wait_for(cfg, cfg.idle_seconds, [&] { return server_is_idle(cfg.status_url, cfg.api_key); }))
        return {Kind::Failed, "requests are still running; the new version is installed but not started"};
    say(cfg, "Restarting the server");
    std::string why;
    if (restart_and_wait(cfg, why)) return {Kind::Switched, "running the new version"};
    const std::string failed = why;
    say(cfg, "New version failed (" + failed + "), going back");
    if (!swap_current_previous(layout))
        return {Kind::Failed, "new version failed (" + failed + ") and there is no previous version"};
    if (restart_and_wait(cfg, why))
        return {Kind::RolledBack, "new version failed (" + failed + "); the previous one runs again"};
    return {Kind::Failed, "new version failed (" + failed + ") and the previous one did not start (" + why + ")"};
}

SwitchOutcome roll_back_to_previous(const Layout& layout, const SwitchConfig& cfg) {
    say(cfg, "Waiting for running requests to finish");
    if (!wait_for(cfg, cfg.idle_seconds, [&] { return server_is_idle(cfg.status_url, cfg.api_key); }))
        return {Kind::Failed, "requests are still running; nothing was changed"};
    const std::string cur = linked_version(layout, "current"), prev = linked_version(layout, "previous");
    // After a rollback `previous` is the newer release: going on would move forward again
    if (!cur.empty() && !prev.empty() && version_less(cur, prev))
        return {Kind::Failed, "running " + cur + ", the older version; there is nothing to roll back to (" + prev +
                                  " is the newer one: tona update --again takes it)"};
    if (!swap_current_previous(layout)) return {Kind::Failed, "there is no previous version"};
    say(cfg, "Restarting the server");
    std::string why;
    if (restart_and_wait(cfg, why)) return {Kind::Switched, "running the previous version"};
    return {Kind::Failed, "the previous version did not start (" + why + ")"};
}

}  // namespace tona::update
