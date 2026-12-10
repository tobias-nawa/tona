// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Git for Windows discovery and script-launching helpers declared in core/sys.h.
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "core/sys.h"

namespace tona::install {

std::string with_separator(const std::string& path, char sep) {
    std::string out = path;
    for (char& c : out)
        if (c == '/' || c == '\\') c = sep;
    return out;
}

std::optional<std::string> find_git_bash(const std::string& git_exe, const std::function<std::string(const char*)>& env,
                                         const std::function<bool(const std::string&)>& exists) {
    // <git>/cmd/git.exe or <git>/bin/git.exe: two levels up is the Git for Windows folder
    std::string base = with_separator(git_exe, '/');
    for (int i = 0; i < 2; i++) {
        const size_t cut = base.find_last_of('/');
        base.resize(cut == std::string::npos ? 0 : cut);
    }
    std::vector<std::string> candidates;
    if (!base.empty() && !git_exe.empty())
        for (const char* sub : {"/bin/bash.exe", "/usr/bin/bash.exe"}) candidates.push_back(base + sub);
    for (const char* var : {"ProgramFiles", "ProgramW6432", "LocalAppData"}) {
        const std::string dir = env(var);
        if (!dir.empty()) candidates.push_back(with_separator(dir, '/') + "/Git/bin/bash.exe");
    }
    for (const std::string& c : candidates)
        if (exists(c)) return c;
    return std::nullopt;
}

std::optional<std::string> git_bash() {
#ifdef _WIN32
    const std::optional<std::string> git = which("git");
    return find_git_bash(
        git.value_or(""),
        [](const char* name) {
            const char* v = std::getenv(name);
            return std::string(v ? v : "");
        },
        [](const std::string& p) {
            std::error_code ec;
            return std::filesystem::is_regular_file(p, ec);
        });
#else
    return std::nullopt;
#endif
}

std::string windows_step_script(const std::string& repo, const std::string& cmd) {
    return "cd " + quote(with_separator(repo, '/')) + " || exit 1\n" + cmd + "\n";
}

std::string bash_command_line(const std::string& bash, const std::string& script_path) {
    // cmd.exe /C drops the first and the last quote of a line that starts with a quote and holds more than two
    // (`"C:\Program Files\Git\bin\bash.exe" "x.sh"` then runs `C:\Program`); one more pair around the line keeps both
    return "\"\"" + bash + "\" \"" + script_path + "\"\"";
}

}  // namespace tona::install
