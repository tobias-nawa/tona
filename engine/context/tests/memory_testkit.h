// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared helpers of the project memory tests (#1642): checks, a scratch folder, and a search of every file below it.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>

namespace tona::context::memory_test {

namespace fs = std::filesystem;

inline void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

// The value of an optional that a test reads next: absent ends the test with a message (a plain `.value()` is flagged)
template <class T>
const T& must(const std::optional<T>& o) {
    if (!o.has_value()) {
        std::fprintf(stderr, "CHECK FAILED: the value is missing\n");
        std::abort();
    }
    return *o;
}

#define CHECK(expr) ::tona::context::memory_test::require((expr), #expr)

// A fresh folder under the system's temporary folder, removed at the end of the scope.
struct Scratch {
    fs::path dir;
    explicit Scratch(const char* name) {
        const auto t = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = fs::temp_directory_path() / (std::string("tona-") + name + "-" + std::to_string(t));
        fs::create_directories(dir);
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
};

// True when `needle` occurs in any file below `dir` (names are not searched, content is).
inline bool anywhere_below(const fs::path& dir, const std::string& needle) {
    std::error_code ec;
    for (const auto& de : fs::recursive_directory_iterator(dir, ec)) {
        if (!de.is_regular_file(ec)) continue;
        std::ifstream in(de.path(), std::ios::binary);
        const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (raw.contains(needle)) return true;
    }
    return false;
}

inline size_t files_below(const fs::path& dir) {
    std::error_code ec;
    size_t n = 0;
    if (!fs::exists(dir, ec)) return 0;
    for (const auto& de : fs::recursive_directory_iterator(dir, ec)) n += de.is_regular_file(ec);
    return n;
}

inline const char* kKeyA = "00000000000000a1";
inline const char* kKeyB = "00000000000000b2";

}  // namespace tona::context::memory_test
