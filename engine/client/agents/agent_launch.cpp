// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/agents/agent_launch.h"

#ifdef _WIN32
#include <direct.h>
#include <windows.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <ostream>

#include "base/env.h"
#include "client/agents/agent_server.h"
#include "client/views/format.h"
#include "core/config.h"
#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

// The working directory as the user spelled it (symbolic links not resolved), as a shell shows it in $PWD. The
// project name comes from this path.
std::string logical_dir(const std::string& arg) {
    fs::path p(arg);
    if (p.is_relative()) {
        const char* pwd = std::getenv("PWD");
        std::error_code ec;
        const fs::path base = pwd && *pwd && fs::equivalent(pwd, ".", ec) ? fs::path(pwd) : fs::current_path(ec);
        p = base / p;
    }
    p = p.lexically_normal();
    return p.has_filename() || p == p.root_path() ? p.string() : p.parent_path().string();
}

std::string project_of(const std::string& dir) {
    // ${PWD##*/}: everything after the last slash, so the root directory has no name; strip control chars so the
    // project name cannot inject HTTP headers (X-Tona-Project).
    const size_t slash = dir.find_last_of("/\\");
    const std::string raw = slash == std::string::npos ? dir : dir.substr(slash + 1);
    std::string clean;
    clean.reserve(raw.size());
    for (const char c : raw) {
        const auto uc = static_cast<unsigned char>(c);
        if (uc >= 0x20 && uc != 0x7f) clean.push_back(c);
    }
    return clean;
}

std::string conf_value(const install::Values& v, const char* key, const std::string& fallback) {
    const auto it = v.find(key);
    return it != v.end() && !it->second.empty() ? it->second : fallback;
}

std::string env_or(const char* name, const std::string& fallback) {
    const char* v = tona::env::text(name);
    return v ? v : fallback;
}

// Starts the server if none answers. Returns false when it could not; `started` says whether this call started it.
bool ensure_server(const Env& env, Control& control, LaunchIo& io, bool& started, const std::string& api_key) {
    if (const auto up = server_up_or_busy(env.port, api_key, *io.out, *io.err)) return *up;
    *io.out << "tona-server is not running, starting it ...\n";
    if (const std::string err = control.start(); !err.empty()) return *io.err << "tona: " << err << "\n", false;
    started = true;
    return true;
}

// The question on exit: only for a server this call started, and only when no conversation runs
void offer_stop(const Env& env, Control& control, LaunchIo& io, const std::string& api_key) {
    if (server_engine_state(env.port, api_key) != "idle") return;
    const std::string a = io.ask ? io.ask("Stop tona-server (frees RAM and GPU)? [Y/n] ") : std::string();
    if (a == "n" || a == "N" || a == "no") {
        *io.out << "keeps running, stop it later with: tona stop\n";
        return;
    }
    if (const std::string err = control.stop(); !err.empty())
        *io.err << "tona: " << err << "\n";
    else
        *io.out << "stopped\n";
}

}  // namespace

AgentSettings agent_settings(const Env& env) {
    const install::Values conf = install::read_values(env.conf);
    AgentSettings s;
    s.tools = env_or("TONA_TOOLS", "");
    s.compact = env_or("TONA_COMPACT", s.compact);
    s.mode = env_or("TONA_MODE", s.mode);
    s.effort = env_or("TONA_EFFORT", conf_value(conf, "TONA_EFFORT", s.effort));
    s.pi_dir = env_or("PI_CODING_AGENT_DIR", install::home() + "/.pi/agent");
    return s;
}

namespace {

std::string collapse_newlines(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\r' || s[i] == '\n') {
            if (s[i] == '\r' && i + 1 < s.size() && s[i + 1] == '\n') i++;
            out.push_back(' ');
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

bool is_win_batch(const std::string& exe) {
    const std::string ext = fs::path(exe).extension().string();
    return ext == ".cmd" || ext == ".bat" || ext == ".CMD" || ext == ".BAT";
}

bool has_unsafe_cmd_char(std::string_view s) { return s.find_first_of("\"%!\r\n") != std::string_view::npos; }

bool has_js_ext(std::string_view p) {
    return p.ends_with(".js") || p.ends_with(".mjs") || p.ends_with(".cjs") || p.ends_with(".JS");
}

bool safe_rel_js_path(std::string_view raw, fs::path& rel) {
    if (raw.empty() || raw.front() == '/' || raw.front() == '\\' || raw.contains(':') || !has_js_ext(raw)) return false;
    std::string norm(raw);
    std::replace(norm.begin(), norm.end(), '\\', '/');
    fs::path p(norm);
    for (const fs::path& part : p)
        if (part == "..") return false;
    rel = p.lexically_normal();
    return !rel.empty() && !rel.is_absolute();
}

bool extract_npm_shim_rel(std::string_view text, fs::path& rel) {
    constexpr std::string_view kMarkers[] = {"%dp0%\\", "%~dp0\\", "%dp0%/", "%~dp0/"};
    for (const std::string_view marker : kMarkers) {
        size_t pos = 0;
        while ((pos = text.find(marker, pos)) != std::string_view::npos) {
            const size_t start = pos + marker.size();
            const size_t end = text.find_first_of("\"\r\n\t ", start);
            const std::string_view cand = text.substr(start, end == std::string_view::npos ? end : end - start);
            if (safe_rel_js_path(cand, rel)) return true;
            pos = start;
        }
    }
    return false;
}

std::string find_shim_node(const fs::path& base_dir) {
    std::error_code ec;
    for (const char* name : {"node.exe", "node"}) {
        const fs::path sibling = base_dir / name;
        if (fs::is_regular_file(sibling, ec)) return sibling.string();
    }
    if (const auto w = install::which("node.exe")) return *w;
    if (const auto w = install::which("node")) return *w;
    return {};
}

bool path_within_dir(const fs::path& candidate, const fs::path& base_dir) {
    std::error_code ec;
    const fs::path c_base = fs::weakly_canonical(base_dir, ec);
    if (ec) return false;
    const fs::path c_cand = fs::weakly_canonical(candidate, ec);
    if (ec) return false;
    auto bi = c_base.begin(), ci = c_cand.begin();
    for (; bi != c_base.end(); ++bi, ++ci)
        if (ci == c_cand.end() || *bi != *ci) return false;
    return ci != c_cand.end();
}

}  // namespace

std::string quote_cmd_arg(const std::string& arg) {
    std::string flat = collapse_newlines(arg);
    const bool needs_quote = flat.empty() || flat.find_first_of(" \t\v\"&|<>^()%!;,=") != std::string::npos;
    if (!needs_quote) return flat;
    std::string out = "\"";
    size_t backslashes = 0;
    for (const char c : flat) {
        if (c == '\\') {
            backslashes++;
        } else if (c == '"') {
            out.append(backslashes * 2 + 1, '\\');
            out.push_back('"');
            backslashes = 0;
        } else {
            out.append(backslashes, '\\');
            backslashes = 0;
            out.push_back(c);
        }
    }
    out.append(backslashes * 2, '\\');
    out.push_back('"');
    return out;
}

bool resolve_npm_cmd_shim(const std::string& cmd_path, std::string& out_node, std::string& out_script) {
    out_node.clear();
    out_script.clear();
    if (!is_win_batch(cmd_path)) return false;
    std::error_code ec;
    const fs::path p(cmd_path);
    const uint64_t sz = fs::file_size(p, ec);
    if (ec || sz == 0 || sz > 16384 || !fs::is_regular_file(p, ec)) return false;
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    std::string body(static_cast<size_t>(sz), '\0');
    f.read(body.data(), static_cast<std::streamsize>(sz));
    fs::path rel;
    if (!extract_npm_shim_rel(body, rel)) return false;
    const fs::path base_dir = p.parent_path();
    const fs::path script = (base_dir / rel).make_preferred();
    if (!fs::is_regular_file(script, ec) || !path_within_dir(script, base_dir)) return false;
    const std::string node = find_shim_node(base_dir);
    if (node.empty()) return false;
    out_node = node;
    out_script = script.string();
    return true;
}

bool build_win_cmdline_checked(const std::string& exe, const std::vector<std::string>& args, std::string& out,
                               std::string& err, const std::string& cmd_exe) {
    out.clear();
    err.clear();
    if (!is_win_batch(exe)) {
        std::string inner = install::quote_win_arg(exe);
        for (const std::string& a : args) inner += " " + install::quote_win_arg(a);
        out = std::move(inner);
        return true;
    }
    if (has_unsafe_cmd_char(exe)) {
        err = "cannot launch Windows batch script with quotes, %, !, or newlines in path: " + exe;
        return false;
    }
    for (const std::string& a : args) {
        if (has_unsafe_cmd_char(a)) {
            err = "cannot pass quotes, %, !, or newlines to Windows batch launcher: " + exe;
            return false;
        }
    }
    std::string inner = quote_cmd_arg(exe);
    for (const std::string& a : args) inner += " " + quote_cmd_arg(a);
    // cmd.exe /d /s /c "<inner>" strips only the outer quotes, keeping safe quoted paths and arguments intact.
    out = install::quote_win_arg(cmd_exe) + " /d /s /c \"" + inner + "\"";
    return true;
}

std::string build_win_cmdline(const std::string& exe, const std::vector<std::string>& args) {
    std::string out, err;
    return build_win_cmdline_checked(exe, args, out, err) ? out : std::string{};
}

namespace {

unsigned char ascii_lower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c - 'A' + 'a') : c;
}

struct AsciiCaseInsensitiveLess {
    bool operator()(const std::string& a, const std::string& b) const {
        const size_t n = std::min(a.size(), b.size());
        for (size_t i = 0; i < n; i++) {
            const unsigned char ca = ascii_lower(static_cast<unsigned char>(a[i]));
            const unsigned char cb = ascii_lower(static_cast<unsigned char>(b[i]));
            if (ca != cb) return ca < cb;
        }
        return a.size() < b.size();
    }
};

}  // namespace

std::vector<char> build_win_env_block(const std::vector<std::string>& existing, const std::string& cwd,
                                      const std::vector<std::pair<std::string, std::string>>& extra) {
    std::map<std::string, std::string, AsciiCaseInsensitiveLess> entries;
    for (const std::string& entry : existing) {
        const size_t eq = entry.find('=');
        if (eq == std::string::npos || eq == 0) continue;
        const std::string k = entry.substr(0, eq);
        entries.erase(k);
        entries.emplace(k, entry.substr(eq + 1));
    }
    if (!cwd.empty()) {
        entries.erase("PWD");
        entries.emplace("PWD", cwd);
    }
    for (const auto& [k, v] : extra) {
        entries.erase(k);
        entries.emplace(k, v);
    }
    std::vector<char> block;
    for (const auto& [k, v] : entries) {
        block.insert(block.end(), k.begin(), k.end());
        block.push_back('=');
        block.insert(block.end(), v.begin(), v.end());
        block.push_back('\0');
    }
    if (block.empty()) block.push_back('\0');
    block.push_back('\0');
    return block;
}

#ifdef _WIN32
namespace {

std::string win_system_cmd_exe() {
    char sys_dir[MAX_PATH];
    const UINT n = GetSystemDirectoryA(sys_dir, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return {};
    std::string p(sys_dir, n);
    if (!p.empty() && p.back() != '\\') p.push_back('\\');
    return p + "cmd.exe";
}

std::vector<char> build_win_env(const std::string& cwd, const std::vector<std::pair<std::string, std::string>>& extra) {
    std::vector<std::string> existing;
    if (LPCH raw = GetEnvironmentStringsA()) {
        for (const char* p = raw; *p;) {
            existing.emplace_back(p);
            p += existing.back().size() + 1;
        }
        FreeEnvironmentStringsA(raw);
    }
    std::vector<std::pair<std::string, std::string>> merged = extra;
    merged.emplace_back("NoDefaultCurrentDirectoryInExePath", "1");
    return build_win_env_block(existing, cwd, merged);
}

int spawn_agent_win32(const AgentCommand& cmd, const std::string& cwd, std::ostream& err) {
    const std::optional<std::string> resolved = install::which(cmd.program);
    std::string exe = resolved ? *resolved : cmd.program;
    std::vector<std::string> args = cmd.args;
    std::string node_exe, script_path;
    if (is_win_batch(exe) && resolve_npm_cmd_shim(exe, node_exe, script_path)) {
        exe = std::move(node_exe);
        args.insert(args.begin(), std::move(script_path));
    }
    const bool batch = is_win_batch(exe);
    std::error_code ec;
    if (!fs::is_regular_file(exe, ec)) return err << "tona: cannot start " << cmd.program << "\n", 127;
    const std::string app_path = batch ? win_system_cmd_exe() : exe;
    if (app_path.empty() || !fs::is_regular_file(app_path, ec))
        return err << "tona: cannot resolve System32\\cmd.exe\n", 127;
    std::string cmdline, cmd_err;
    if (!build_win_cmdline_checked(exe, args, cmdline, cmd_err, app_path)) return err << "tona: " << cmd_err << "\n", 1;
    std::vector<char> env = build_win_env(cwd, cmd.env);
    STARTUPINFOA si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    DWORD old_mode = 0;
    const BOOL mode_set = SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX, &old_mode);
    const BOOL ok =
        CreateProcessA(app_path.c_str(), cmdline.data(), nullptr, nullptr, TRUE, 0, env.data(), nullptr, &si, &pi);
    if (mode_set) SetThreadErrorMode(old_mode, nullptr);
    if (!ok) {
        err << "tona: cannot start " << cmd.program << "\n";
        return 127;
    }
    SetConsoleCtrlHandler(nullptr, TRUE);
    WaitForSingleObject(pi.hProcess, INFINITE);
    SetConsoleCtrlHandler(nullptr, FALSE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(code);
}

bool change_dir(const std::string& path) { return _chdir(path.c_str()) == 0; }

}  // namespace
#else
namespace {

int spawn_agent_posix(const AgentCommand& cmd, const std::string& cwd, std::ostream& err) {
    std::vector<char*> argv{const_cast<char*>(cmd.program.c_str())};
    for (const std::string& a : cmd.args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    struct sigaction ignore{}, old_int{}, old_quit{};
    ignore.sa_handler = SIG_IGN;
    sigaction(SIGINT, &ignore, &old_int);
    sigaction(SIGQUIT, &ignore, &old_quit);
    const pid_t pid = ::fork();
    if (pid == 0) {
        sigaction(SIGINT, &old_int, nullptr);  // the agent gets the signals as if tona were not there
        sigaction(SIGQUIT, &old_quit, nullptr);
        if (!cwd.empty()) ::setenv("PWD", cwd.c_str(), 1);
        for (const auto& [k, v] : cmd.env) ::setenv(k.c_str(), v.c_str(), 1);
        ::execvp(argv[0], argv.data());
        std::perror(argv[0]);
        ::_exit(127);
    }
    int status = 0;
    if (pid > 0) {
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
    }
    sigaction(SIGINT, &old_int, nullptr);
    sigaction(SIGQUIT, &old_quit, nullptr);
    if (pid < 0) return err << "tona: cannot start " << cmd.program << "\n", 1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

bool change_dir(const std::string& path) { return ::chdir(path.c_str()) == 0; }

}  // namespace
#endif

int spawn_agent(const AgentCommand& cmd, const std::string& cwd, std::ostream& err) {
#ifdef _WIN32
    return spawn_agent_win32(cmd, cwd, err);
#else
    return spawn_agent_posix(cmd, cwd, err);
#endif
}

namespace {

void populate_server_models(int port, AgentContext& c) {
    c.models = server_models(port, c.key);
    if (c.models.empty()) {
        server_model_names(port, c.key, c.model_id, c.model_name);
        c.vision = server_reads_images(port, c.key);
        return;
    }
    const AgentModel* active = &c.models.front();
    for (const AgentModel& m : c.models)
        if (m.active) active = &m;
    c.model_id = active->id;
    c.model_name = active->name;
    c.vision = active->vision;
    if (c.n_ctx == 0 && active->n_ctx > 0) c.n_ctx = active->n_ctx;
}

// -1: go on; help must not load a model
int precheck(const std::string& agent, const std::vector<std::string>& rest, LaunchIo& io) {
    if (is_agent(agent) && !rest.empty())
        if (const int rc = first_argument(agent, rest[0], *io.out, *io.err); rc >= 0) return rc;
    if (is_agent(agent) && install::which(agent)) return -1;
    const std::string docs = std::string("\nSupported agents and their installation: ") + kAgentDocs + "\n";
    return *io.err << "tona: " << agent << " is not installed" << docs, 1;
}

}  // namespace

int run_agent(const Env& env, Control& control, const std::vector<std::string>& args, LaunchIo& io,
              const LaunchOptions& options) {
    const std::string agent = args.empty() ? "" : args[0];
    std::vector<std::string> rest(args.size() > 1 ? args.begin() + 1 : args.end(), args.end());
    if (const int rc = precheck(agent, rest, io); rc >= 0) return rc;
    // The first argument may be the project folder (the control centre starts agents this way); the agent runs in it
    // and X-Tona-Project names it. Other arguments go to the agent as they are.
    std::error_code ec;
    std::string cwd;
    if (!rest.empty() && !rest[0].empty() && fs::is_directory(rest[0], ec)) {
        cwd = logical_dir(rest[0]);
        if (!change_dir(rest[0])) return *io.err << "tona: cannot enter " << rest[0] << "\n", 1;
        rest.erase(rest.begin());
    } else {
        cwd = logical_dir(".");
    }
    const std::string api_key = load_local_api_key(env);
    bool started = false;
    if (!ensure_server(env, control, io, started, api_key)) return 1;
    if (!wait_until_ready(env.port, options.wait_s, *io.out, *io.err, api_key)) return 1;

    AgentContext c;
    c.port = env.port;
    c.key = api_key.empty() ? "local" : api_key;
    c.n_ctx = server_context_size(env.port);
    populate_server_models(env.port, c);
    c.project = project_of(cwd);
    c.state_dir = env.state_dir;
    c.hint_file = env.state_dir + "/agent-hint.md";
    c.hint_text = hint_text(env.port);
    c.settings = agent_settings(env);
    if (const std::string err = write_file_atomic(c.hint_file, c.hint_text + "\n"); !err.empty())
        return *io.err << "tona: " << err << "\n", 1;
    AgentCommand cmd;
    if (const std::string err = agent_command(agent, c, rest, cmd); !err.empty())
        return *io.err << "tona: " << err << "\n", 1;

    const int rc = spawn_agent(cmd, cwd, *io.err);
    if (started) offer_stop(env, control, io, api_key);
    return rc;
}

}  // namespace tona::client
