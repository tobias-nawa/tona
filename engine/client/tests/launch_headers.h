// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Helper of the launcher tests (#1642).
#pragma once

#include <string>

#include "base/project_key.h"

// The headers without the key and path lines of project memory (#1642), whose values depend on the folder; the key
// must be 16 hex digits, and the path is percent-encoded so that it never holds a line break.
inline std::string without_project_key(const std::string& headers, std::string* key = nullptr) {
    std::string out;
    size_t at = 0;
    while (at <= headers.size()) {
        size_t end = headers.find('\n', at);
        if (end == std::string::npos) end = headers.size();
        const std::string line = headers.substr(at, end - at);
        at = end + 1;
        if (line.starts_with("X-Tona-Project-Key: ")) {
            if (key) *key = line.substr(20);
            continue;
        }
        if (line.starts_with("X-Tona-Project-Path: ")) continue;
        out += (out.empty() ? "" : "\n") + line;
    }
    return out;
}

// The headers are the expected line and the compact window, with the key of 16 hex digits and the path in between
inline bool project_headers_ok(const std::string& headers, const std::string& first_line) {
    std::string key;
    return without_project_key(headers, &key) == first_line + "\nX-Tona-Compact: 128000" && key.size() == 16 &&
           tona::base::valid_project_key(key);
}
