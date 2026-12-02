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
// Runs a command through sh -c; on_line gets each output line as soon as it is complete (\r also ends a line, so
// progress bars come through)
RunResult run(const std::string& cmd, const std::function<void(const std::string&)>& on_line = {});
// single-quoted word for sh (config files use it too)
std::string quote(const std::string& s);
// word for the shell that run() uses: single-quoted for sh, double-quoted for cmd.exe
std::string shell_arg(const std::string& s);

// Folder of the settings of a release installation: ~/.config/tona, on Windows %LOCALAPPDATA%\tona\config
std::string config_dir();
// `base` as a program of this platform: "<base>.exe" on Windows, else unchanged
std::string exe_name(const std::string& base);
// The path in the separators of this platform (Windows: backslashes), for what the user reads
std::string native_path(const std::string& p);

// A background process that outlives the caller: its own session or, on Windows, a detached process outside the
// caller's job, with stdout and stderr appended to `log_file` and `env` added. Returns the pid, 0 on failure.
uint32_t spawn_detached(const std::vector<std::string>& argv,
                        const std::vector<std::pair<std::string, std::string>>& env, const std::string& log_file);
bool process_alive(uint32_t pid);
// File name of the program of process `pid` ("tona.exe", "sleep"), empty when it is gone or cannot be read
std::string process_name(uint32_t pid);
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
