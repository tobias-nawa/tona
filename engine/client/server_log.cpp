// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/server_log.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <sstream>

#include "client/views/term.h"
#include "core/sys.h"

namespace tona::client {

namespace {

// 60 lines of a few hundred characters fit; a longer line is cut at its start by the tail
constexpr std::streamoff kTailBytes = 65536;

std::string lower(std::string_view s) {
    std::string out(s);
    std::ranges::transform(out, out.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return out;
}

bool is_drive_path(std::string_view s, size_t i) {
    return i + 2 < s.size() && std::isalpha((unsigned char)s[i]) && s[i + 1] == ':' &&
           (s[i + 2] == '\\' || s[i + 2] == '/');
}

bool starts_path(std::string_view s, size_t i) {
    const bool start = i == 0 || std::string_view(" \t'\"(").contains(s[i - 1]);
    if (!start) return false;
    return (s[i] == '/' && i + 1 < s.size() && s[i + 1] != ' ') || is_drive_path(s, i);
}

// The end of the path that starts at `i`: the next ": " (the message follows), the closing quote or bracket, or the end
size_t path_end(std::string_view s, size_t i) {
    const char quote = i > 0 && (s[i - 1] == '\'' || s[i - 1] == '"') ? s[i - 1] : (i > 0 && s[i - 1] == '(' ? ')' : 0);
    for (size_t j = i + 1; j < s.size(); j++) {
        if (s[j] == ':' && j + 1 < s.size() && s[j + 1] == ' ') return j;
        if (quote && s[j] == quote) return j;
    }
    return s.size();
}

// "…/m.gguf" for "/home/u/.local/share/tona/models/m.gguf": the file name says which file it is, the ellipsis and the
// separator keep it a path (the screen walker takes a word with a separator for a path and a bare model file name for
// an internal name, which a person should not have to read). A path in the root folder, or one that ends in a
// separator, stays whole.
std::string name_of_path(std::string_view path) {
    const size_t last = path.find_last_of("/\\");
    if (last == std::string_view::npos || last + 1 == path.size() || last == 0 || (last == 2 && is_drive_path(path, 0)))
        return std::string(path);
    return "…" + std::string(path.substr(last));
}

std::string shorten_paths(std::string_view s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        if (!starts_path(s, i)) {
            out += s[i++];
            continue;
        }
        const size_t end = path_end(s, i);
        const std::string_view path = s.substr(i, end - i);
        out += name_of_path(path);
        i = end;
    }
    return out;
}

}  // namespace

std::string shorten_error(std::string_view line, int max_width) {
    std::string text = install::trim(std::string(line));
    for (const std::string_view prefix : {"Error while loading:", "Error:"})
        if (text.starts_with(prefix)) {
            text = install::trim(text.substr(prefix.size()));
            break;
        }
    text = shorten_paths(text);
    if (max_width > 1 && top::width(text) > max_width) text = top::fit(text, max_width - 1) + "…";
    return text;
}

std::string last_start_error(const Env& env) {
    if (env.background()) return last_error_of_file(env.server_log());
    if (!install::which("journalctl")) return {};
    const install::RunResult r =
        install::run("journalctl --user _SYSTEMD_USER_UNIT=tona-server.service -n 5 -o cat --no-pager 2>/dev/null");
    return last_error_line(log_lines(r.out, 1));
}

std::string log_source(const Env& env) {
    return env.background() ? install::native_path(env.server_log()) : "journalctl --user -u tona-server";
}

std::vector<std::string> read_server_log(const Env& env, size_t max_lines) {
    if (env.background()) return read_log_file(env.server_log(), max_lines);
    if (!install::which("journalctl")) return {};
    const install::RunResult r = install::run("journalctl --user -u tona-server -n " + std::to_string(max_lines) +
                                              " -o cat --no-pager 2>/dev/null");
    return log_lines(r.out, max_lines);
}

std::vector<std::string> log_lines(std::string_view text, size_t max_lines) {
    std::vector<std::string> lines;
    for (size_t a = 0, b; a < text.size(); a = b + 1) {
        b = text.find('\n', a);
        if (b == std::string_view::npos) b = text.size();
        const std::string clean = top::sanitize_terminal_text(text.substr(a, b - a));
        if (clean.find_first_not_of(" \t\r") != std::string::npos) lines.push_back(clean);
    }
    if (lines.size() > max_lines) lines.erase(lines.begin(), lines.end() - (std::ptrdiff_t)max_lines);
    return lines;
}

std::vector<std::string> read_log_file(const std::string& path, size_t max_lines) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return {};
    const auto size = static_cast<std::streamoff>(file.tellg());
    file.seekg(size > kTailBytes ? size - kTailBytes : 0);
    std::ostringstream tail;
    tail << file.rdbuf();
    std::string text = tail.str();
    // A tail that starts inside a line would show half a line first
    if (size > kTailBytes)
        if (const size_t nl = text.find('\n'); nl != std::string::npos) text.erase(0, nl + 1);
    return log_lines(text, max_lines);
}

std::string last_error_line(const std::vector<std::string>& lines) {
    if (lines.empty()) return {};
    const std::string& last = lines.back();
    const size_t first = last.find_first_not_of(" \t");
    return first != std::string::npos && last.compare(first, 5, "Error") == 0 ? last.substr(first) : std::string{};
}

std::string last_error_of_file(const std::string& path) { return last_error_line(read_log_file(path, 1)); }

bool is_memory_error(std::string_view error) {
    // The words of the memory errors the engine throws (VRAM plans, allocations, loaders)
    static constexpr std::array<std::string_view, 8> kWords = {"out of memory", "not enough",     "cannot hold",
                                                               "does not fit",  "do not fit",     "too little",
                                                               "insufficient",  "cannot allocate"};
    const std::string text = lower(error);
    return std::ranges::any_of(kWords, [&](std::string_view w) { return text.contains(w); });
}

}  // namespace tona::client
