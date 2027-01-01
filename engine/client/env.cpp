// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/env.h"

#include <cctype>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>

#include "base/env.h"
#include "core/config.h"
#include "core/release/release_steps.h"
#include "core/service/port.h"
#include "core/sys.h"
#include "core/unit.h"
#include "update/config.h"
#include "update/switch.h"
#include "update/updater.h"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

// The repository above the program: a justfile and engine/CMakeLists.txt. Both are required so that a stray justfile in
// a parent directory of an installation is never taken for a checkout, and a release installation never looks for one:
// a justfile higher up in the file system would get `just` to run code that is not ours.
std::string find_repo(const std::string& exe_path) {
    if (update::install_root_from_exe(exe_path).has_value()) return {};
    const fs::path exe(exe_path);
    update::Layout layout;
    layout.root = update::install_root_for(exe_path);
    if (!layout.root.empty() && update::Updater::runs_from_release(layout, exe_path)) return {};
    fs::path dir = exe.parent_path();
    for (int up = 0; !dir.empty() && up < 8; ++up, dir = dir.parent_path()) {
        std::error_code ec;
        if (fs::exists(dir / "justfile", ec) && fs::exists(dir / "engine" / "CMakeLists.txt", ec)) return dir.string();
        if (dir == dir.root_path()) break;
    }
    return {};
}

std::optional<int> parse_valid_port(std::string_view text) {
    if (text.empty()) return std::nullopt;
    int value = 0;
    const char* begin = text.data();
    const char* end = begin + text.size();
    const auto r = std::from_chars(begin, end, value);
    if (r.ec != std::errc() || r.ptr != end || value < 1 || value > 65535) return std::nullopt;
    return value;
}

int port_from(const std::string& conf) {
    const char* p = tona::env::text("TONA_PORT");
    if (p != nullptr) {
        if (const auto env_port = parse_valid_port(p)) return *env_port;
    }
    int fallback = tona::kDefaultPort;
    const install::Values v = install::read_values(conf);
    if (const auto it = v.find("TONA_PORT"); it != v.end()) {
        if (const auto conf_port = parse_valid_port(it->second)) fallback = *conf_port;
    }
    if (p != nullptr) {
        std::fprintf(stderr, "TONA_PORT: \"%s\" is not a valid port (1..65535), using %d\n", p, fallback);
    }
    return fallback;
}

std::string dir_from(const install::Values& v, const char* key, const std::string& fallback) {
    if (const char* env_val = tona::env::text(key); env_val && *env_val) return env_val;
    if (const auto it = v.find(key); it != v.end() && !it->second.empty()) return it->second;
    return fallback;
}

std::string_view authority_host(std::string_view authority) {
    if (authority.empty() || authority.contains('@')) return {};
    if (authority.front() == '[') {
        const size_t close = authority.find(']');
        if (close == std::string_view::npos) return {};
        const std::string_view tail = authority.substr(close + 1);
        return (tail.empty() || tail.front() == ':') ? authority.substr(0, close + 1) : std::string_view{};
    }
    const size_t colon = authority.find(':');
    return colon == std::string_view::npos ? authority : authority.substr(0, colon);
}

std::string_view http_url_host(std::string_view url) {
    const size_t sep = url.find("://");
    if (sep == std::string_view::npos) return {};
    std::string scheme(url.substr(0, sep));
    for (char& ch : scheme)
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    if (scheme != "http" && scheme != "https") return {};
    const std::string_view rest = url.substr(sep + 3);
    const size_t end = rest.find_first_of("/?#");
    const std::string_view authority = end == std::string_view::npos ? rest : rest.substr(0, end);
    if (authority.contains('\\')) return {};
    const std::string_view host = authority_host(authority);
    if (host.empty() || host == "[]") return {};
    return host;
}

std::string normalize_release_root(const std::string& root) {
    if (root.empty()) return {};
    std::string out = fs::path(root).lexically_normal().generic_string();
    while (out.size() > 1 && out.back() == '/') {
        if (out.size() == 3 && out[1] == ':') break;
        out.pop_back();
    }
    return out;
}

}  // namespace

bool is_http_url(std::string_view url) { return !http_url_host(url).empty(); }

bool is_loopback_url(std::string_view url) {
    const std::string_view host = http_url_host(url);
    if (host.empty()) return false;
    std::string lower(host);
    for (char& ch : lower)
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    return lower == "127.0.0.1" || lower == "localhost" || lower == "[::1]";
}

Env Env::for_checkout(const std::string& repo) {
    Env e;
    e.repo = repo;
    e.conf = install::conf_path(repo);
    e.models_dir = repo + "/work/models";
    e.state_dir = repo + "/work/tona";
    e.port = port_from(e.conf);
    return e;
}

Env Env::for_release(const std::string& root) {
    Env e;
    e.release = true;
#ifdef __APPLE__
    e.macos = true;
#elif defined(_WIN32)
    e.windows = true;
#else
    e.no_systemd = !update::systemd_user_available();
#endif
    e.root = normalize_release_root(root);
    e.conf = install::config_dir() + "/tona.conf";
    const install::Values v = install::read_values(e.conf);
    e.models_dir = dir_from(v, "TONA_MODELS_DIR", e.root + "/models");
    if (const std::string bad = install::models_dir_conflict(e.root, e.models_dir); !bad.empty()) {
        e.config_error = bad + "; using " + e.root + "/models";  // uninstall would take the models with the install
        e.models_dir = e.root + "/models";
    }
    e.cache_dir = dir_from(v, "TONA_CACHE_DIR", e.root + "/prompt-cache");
    e.state_dir = update::state_dir();
    e.port = port_from(e.conf);
    return e;
}

Env Env::detect_for(const std::string& exe) {
    if (const std::string repo = exe.empty() ? "" : find_repo(exe); !repo.empty()) return for_checkout(repo);
    return for_release(update::install_root_for(exe));
}

Env Env::detect() { return detect_for(install::self_exe()); }

void remember_running_port(const Env& env, int port) {
    std::error_code ec;
    fs::create_directories(env.state_dir, ec);
    std::ofstream(env.state_dir + "/running-port", std::ios::trunc) << port << "\n";
}

Env following_running_server(const Env& env) {
    const std::string file = env.state_dir + "/running-port";
    int port = 0;
    if (!(std::ifstream(file) >> port) || port < 1 || port > 65535 || port == env.port) return env;
    // A server on the saved port means the restart happened: the note is old, and whatever answers on the old port
    // now is not the server it named
    // A server of ours on the old port that is busy and does not answer still runs there: the note stays
    const install::PortState old_state = install::probe_port(port);
    if (install::probe_port(env.port) == install::PortState::Ours ||
        (old_state != install::PortState::Ours && old_state != install::PortState::Silent)) {
        std::error_code ec;
        fs::remove(file, ec);
        return env;
    }
    Env running = env;
    running.port = port;
    return running;
}

std::string Env::url() const { return std::format("http://127.0.0.1:{}", port); }

install::Target Env::target() const {
    if (release) {
        install::Target t = install::release_target(root);
        if (!models_dir.empty()) t.models_dir = models_dir;
        if (!cache_dir.empty()) t.cache_dir = cache_dir;
        if (!conf.empty()) t.conf_file = conf;
        return t;
    }
    install::Target t;
    t.repo = repo;
    return t;
}

std::string Env::launcher() const {
    return install::exe_name(release ? root + "/current/bin/tona" : repo + "/work/build/engine/tona");
}

std::string Env::server_log() const { return state_dir + "/server.log"; }
std::string Env::server_pid() const { return state_dir + "/server.pid"; }
std::string Env::server_restarting() const { return state_dir + "/server.restarting"; }

namespace {

// macOS has no systemd: the server runs as a background process of the user, started as the unit starts it
// (`tona start --foreground`). That process writes its own pid file, so this start and the LaunchAgent give the same
// state for `tona stop`. A supervisor that waits to start a crashed server again (the file server.restarting) is ended
// first: this start is the start it would make.
std::string macos_start(const Env& e) {
    return std::format(
        "mkdir -p {0} && pid=$(cat {1} 2>/dev/null); name=$(ps -p \"$pid\" -o comm= 2>/dev/null | sed 's#.*/##'); "
        "if [ -n \"$pid\" ] && kill -0 \"$pid\" 2>/dev/null && "
        "{{ [ \"$name\" = tona-server ] || [ \"$name\" = tona ]; }} && [ ! -e {5} ]; then echo 'already running'; "
        "else [ -e {5} ] && [ -n \"$pid\" ] && kill \"$pid\" 2>/dev/null; rm -f {5}; sleep 0.2; "
        "rm -f {1}; TONA_INSTALL_DIR={2} nohup {3} start --foreground >>{4} 2>&1 </dev/null & fi",
        install::quote(e.state_dir), install::quote(e.server_pid()), install::quote(e.root),
        install::quote(e.launcher()), install::quote(e.server_log()), install::quote(e.server_restarting()));
}

}  // namespace

std::string Env::start_command() const {
    if (const char* c = tona::env::text("TONA_START_CMD")) return c;
    if (release && windows) return install::shell_arg(launcher()) + " start --detach";
    if (release && macos) return macos_start(*this);
    if (release && no_systemd) return install::shell_arg(launcher()) + " start --detach";
    if (release) return "systemctl --user reset-failed tona-server 2>/dev/null; systemctl --user start tona-server";
    return std::format("just -f {} port={} start", install::shell_arg(repo + "/justfile"), port);
}

std::string Env::restart_command() const {
    return "systemctl --user reset-failed tona-server 2>/dev/null; systemctl --user restart tona-server";
}

std::string Env::stop_command() const {
    if (release && windows) return install::shell_arg(launcher()) + " stop --detach";
    // Only a process that is still a tona-server (or the tona that is about to become one) is ended, and the command
    // returns when it is gone (at most 30 s, then SIGKILL): a pid file left over from before a reboot may name another
    // program by now. Nothing of ours running is not an error: it says "not running" and exits 0.
    if (release && macos)
        return std::format(
            "pid=$(cat {0} 2>/dev/null); name=$(ps -p \"$pid\" -o comm= 2>/dev/null | sed 's#.*/##'); "
            "if [ -n \"$pid\" ] && {{ [ \"$name\" = tona-server ] || [ \"$name\" = tona ]; }}; then kill \"$pid\" "
            "&& {{ i=0; while kill -0 \"$pid\" 2>/dev/null && [ $i -lt 300 ]; do sleep 0.1; i=$((i+1)); done; "
            "kill -9 \"$pid\" 2>/dev/null; rm -f {0}; }}; else rm -f {0}; echo 'not running'; fi",
            install::quote(server_pid()));
    if (release && no_systemd) return install::shell_arg(launcher()) + " stop --detach";
    if (release) return "systemctl --user stop tona-server";
    return std::format("just -f {} port={} stop", install::shell_arg(repo + "/justfile"), port);
}

std::vector<std::string> Env::just_argv(const std::string& recipe) const {
    return {"just", "-f", repo + "/justfile", "port=" + std::to_string(port), recipe};
}

std::string Env::refresh_unit() const {
    if (!release || background()) return {};
    const std::string dir = install::home() + "/.config/systemd/user";
    const fs::path unit = fs::path(dir) / (std::string(install::kUnitName) + ".service");
    std::error_code ec;
    if (!fs::exists(unit, ec)) return {};
    std::ifstream in(unit);
    if (!in) return {};
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (text == install::render_unit(root) || text.contains("start --foreground")) return {};
    if (const std::string err = install::write_unit_file(root, dir); !err.empty()) return err;
    install::run("systemctl --user daemon-reload");
    return {};
}

install::Settings load_settings(const Env& env) {
    install::Settings defaults;
    defaults.port = env.port;
    return install::load(env.conf, defaults);
}

std::string save_settings(const Env& env, const install::Settings& s) {
    if (s.api_key || s.network) {
        const std::string key_file = install::native_path(install::config_dir() + "/api-key");
        if (const std::string err = install::ensure_api_key(key_file); !err.empty()) return err;
    }
    if (!env.release) return install::save_checked(s, env.repo);
    // The release conf keeps keys that are not Settings (the client's own); only Settings' keys are replaced. The unit
    // and the LaunchAgent hold no settings, so nothing else is written.
    return install::set_values(env.conf, install::parse_values(install::render_release_conf(s)),
                               install::cleared_optional_keys(s));
}

std::string resolve_local_api_key_file(const Env& env) {
    if (const char* v = tona::env::text("TONA_API_KEY_FILE"); v && *v)
        return std::string_view(v) == "none" ? std::string{} : install::native_path(v);
    const install::Values conf = install::read_values(env.conf);
    const auto it = conf.find("TONA_API_KEY_FILE");
    const bool network = conf.contains("TONA_NETWORK") && conf.at("TONA_NETWORK") == "1";
    if (it != conf.end() && !it->second.empty()) {
        if (it->second != "none") return install::native_path(it->second);
        if (!network) return {};
    }
    return install::native_path(install::config_dir() + "/api-key");
}

std::string load_local_api_key(const Env& env) {
    const std::string file = resolve_local_api_key_file(env);
    if (file.empty()) return {};
    std::string key = install::read_file(file);
    while (!key.empty() && std::isspace(static_cast<unsigned char>(key.back()))) key.pop_back();
    return key;
}

std::string load_api_key_for_url(const Env& env, const std::string& url) {
    const char* env_file = tona::env::text("TONA_API_KEY_FILE");
    const bool explicit_env = env_file && *env_file && std::string_view(env_file) != "none";
    if (!is_loopback_url(url) && !explicit_env) return {};
    return load_local_api_key(env);
}

}  // namespace tona::client
