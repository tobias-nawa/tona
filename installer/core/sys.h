// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Small helpers for the installer: read files, find programs, run commands.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tona::install {

std::string read_file(const std::string& path);  // empty if unreadable
std::string trim(const std::string& s);
std::string home();
// path of the running program with its links resolved; empty if unknown
std::string self_exe();
// path of a program in PATH
std::optional<std::string> which(const std::string& cmd);

struct RunResult {
    int status = -1;  // exit status of the command (-1: could not start)
    std::string out;  // stdout and stderr
};
// Runs a command through sh -c (POSIX) or cmd.exe /D /S /C "..." (Windows); on_line gets each output line as soon as
// it is complete (\r also ends a line, so progress bars come through)
RunResult run(const std::string& cmd, const std::function<void(const std::string&)>& on_line = {});
// Runs an executable directly without a shell (execvp on POSIX, CreateProcessW with join_win_cmdline on Windows).
RunResult run_process(const std::vector<std::string>& argv,
                      const std::function<void(const std::string&)>& on_line = {});
// single-quoted word for sh (config files use it too)
std::string quote(const std::string& s);
// word for the shell that run() uses: single-quoted for sh, double-quoted for cmd.exe
std::string shell_arg(const std::string& s);
// Quotes one argument for cmd.exe /D /S /C "...": wraps in double quotes and strips embedded quotes and line breaks.
// Prefer run_process(argv) when launching an executable directly (no shell, so '%' and metacharacters stay literal).
inline std::string quote_cmd_arg(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c != '"' && c != '\r' && c != '\n') out.push_back(c);
    }
    out.push_back('"');
    return out;
}
// Quoting matching Microsoft's CommandLineToArgvW rules for CreateProcess command lines
inline std::string quote_win_arg(const std::string& arg) {
    if (!arg.empty() && arg.find_first_of(" \t\n\v\"") == std::string::npos) return arg;
    std::string out = "\"";
    size_t slashes = 0;
    for (const char c : arg) {
        if (c == '\\') {
            slashes++;
        } else if (c == '"') {
            out.append(slashes * 2 + 1, '\\');
            out.push_back('"');
            slashes = 0;
        } else {
            out.append(slashes, '\\');
            out.push_back(c);
            slashes = 0;
        }
    }
    out.append(slashes * 2, '\\');
    out.push_back('"');
    return out;
}

inline std::string join_win_cmdline(const std::vector<std::string>& argv) {
    std::string cmd;
    for (size_t i = 0; i < argv.size(); i++) {
        if (i > 0) cmd.push_back(' ');
        cmd += quote_win_arg(argv[i]);
    }
    return cmd;
}

// Raw cmd.exe command line for install::run() on Windows: /D skips AutoRun, /S strips only the outer quotes,
// preserving embedded double quotes around paths and arguments verbatim. Callers pass an explicit System32\cmd.exe
// path as both `cmd_exe` and CreateProcessW's lpApplicationName to prevent CWD hijacking.
inline std::string format_cmd_run_cmdline(const std::string& cmd, const std::string& cmd_exe = "cmd.exe") {
    return quote_win_arg(cmd_exe) + " /D /S /C \"" + cmd + "\"";
}

// Raw cmd.exe command line for CreateProcessW: /D skips AutoRun, /S strips only the outer quotes, preserving
// embedded double quotes around paths without CommandLineToArgvW backslash escaping.
inline std::string format_cmd_detached_cmdline(const std::string& script, const std::string& cmd_exe = "cmd.exe") {
    return format_cmd_run_cmdline(script, cmd_exe);
}

// Merges Windows environment entries ("KEY=VALUE") with `overrides` using ASCII case-insensitive key matching and
// returns a double-NUL-terminated UTF-16 block for CreateProcessW with CREATE_UNICODE_ENVIRONMENT.
std::vector<char16_t> build_win_utf16_env_block(
    const std::vector<std::u16string>& existing,
    const std::vector<std::pair<std::u16string, std::u16string>>& overrides);

// Folder of the settings of a release installation: ~/.config/tona, on Windows %LOCALAPPDATA%\tona\config
std::string config_dir();
// `base` as a program of this platform: "<base>.exe" on Windows, else unchanged
std::string exe_name(const std::string& base);
// The path in the separators of this platform (Windows: backslashes), for what the user reads
std::string native_path(const std::string& p);
// `p` with the separators of Windows (backslashes) or of the other systems (slashes). A parameter, so a test can check
// both on any system; native_path() picks the one of this platform.
std::string with_separators(const std::string& p, bool windows);
// A path for what the user reads: the home folder as "~", one style of separators throughout. `windows` as above.
std::string display_path(const std::string& path, const std::string& home, bool windows);
// display_path() for this platform and this user's home
std::string short_path(const std::string& path);
// Absolute, lexically normalized directory path without a trailing separator (except root "/" or "X:\"); empty stays
// empty.
std::string absolute_dir(const std::string& path);

// A background process that outlives the caller: its own session or, on Windows, a detached process outside the
// caller's job, with stdout and stderr appended to `log_file` and `env` added. Returns the pid, 0 on failure.
uint32_t spawn_detached(const std::vector<std::string>& argv,
                        const std::vector<std::pair<std::string, std::string>>& env, const std::string& log_file);
#ifdef _WIN32
// Resolves `<SystemDirectory>\<name>` via GetSystemDirectoryW; returns nullopt on failure, truncation, or separators.
std::optional<std::string> win_system_exe(const std::string& name);
// Runs `script` in a detached cmd.exe process via format_cmd_detached_cmdline(script, cmd_exe) directly with
// CreateProcessW and NUL stdio redirection (no quote_win_arg backslash escaping). Returns the pid, 0 on failure.
uint32_t spawn_cmd_detached(const std::string& script);
// Ids of the running processes whose program file is named `exe_file` ("tona-app.exe"), case does not matter
std::vector<uint32_t> process_ids_named(const std::string& exe_file);
#endif
// Id of this process
uint32_t current_pid();
bool process_alive(uint32_t pid);
// File name of the program of process `pid` ("tona.exe", "sleep"), empty when it is gone or cannot be read
std::string process_name(uint32_t pid);
// Absolute path of the executable file of process `pid` (a " (deleted)" suffix removed), empty when unreadable
std::string process_path(uint32_t pid);
// Ends the process and waits up to `wait_ms` for it to be gone; true when it is gone
bool terminate_process(uint32_t pid, int wait_ms);

// `path` with every / and \ replaced by `sep`: C:\tona/work/profile prints as C:\tona\work\profile on Windows
std::string with_separator(const std::string& path, char sep);

// bash.exe of Git for Windows, never the WSL launcher in System32 that PATH may hold first. It sits in <git>/bin next
// to <git>/cmd/git.exe; else in Program Files. `env` reads an environment variable (empty: unset), `exists` tests a
// file; both are parameters so that tests can simulate a Windows machine.
std::optional<std::string> find_git_bash(const std::string& git_exe, const std::function<std::string(const char*)>& env,
                                         const std::function<bool(const std::string&)>& exists);
// find_git_bash for this machine (git from PATH); nullopt on other systems than Windows
std::optional<std::string> git_bash();
// Windows has no sh: a step runs as a script file in Git Bash. The script text (cd into the repository, then the
// step's command) and the command line that starts it through cmd.exe.
std::string windows_step_script(const std::string& repo, const std::string& cmd);
std::string bash_command_line(const std::string& bash, const std::string& script_path);

}  // namespace tona::install
