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

}  // namespace

std::string log_source(const Env& env) {
    return env.background() ? install::native_path(env.server_log()) : "journalctl --user -u tona-server";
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
