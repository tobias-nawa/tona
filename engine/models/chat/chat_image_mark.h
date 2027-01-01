// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Scanning helpers for in-band image marks ("\x1f<digits>\x1f") inside Message::content. Escaped literal U+001F pairs
// ("\x1f\x1f") are kept verbatim so server/api.cpp split_image_marks unescapes them after rendering.
#pragma once

#include <cctype>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace tona::server {

struct ImageMarkPart {
    bool is_image = false;
    std::string text;
    size_t image_idx = 0;
};

// Matches "\x1f<1..3 digits>\x1f" at s[i], matching server/api.cpp read_mark().
inline bool read_image_mark(std::string_view s, size_t i, size_t& idx, size_t& next) {
    if (i >= s.size() || s[i] != '\x1f') return false;
    size_t j = i + 1;
    idx = 0;
    while (j < s.size() && j - i <= 4 && std::isdigit(static_cast<unsigned char>(s[j])))
        idx = idx * 10 + static_cast<size_t>(s[j++] - '0');
    if (j == i + 1 || j >= s.size() || s[j] != '\x1f') return false;
    next = j + 1;
    return true;
}

inline size_t count_image_marks(std::string_view s) {
    if (!s.contains('\x1f')) return 0;
    size_t n = 0;
    for (size_t i = 0, idx = 0, next = 0; i < s.size();) {
        if (s[i] == '\x1f' && i + 1 < s.size() && s[i + 1] == '\x1f') {
            i += 2;
            continue;
        }
        if (read_image_mark(s, i, idx, next)) {
            ++n;
            i = next;
            continue;
        }
        ++i;
    }
    return n;
}

inline bool has_image_mark(std::string_view s) { return count_image_marks(s) > 0; }

// Splits s into alternating text segments (preserving "\x1f\x1f" escapes) and raw image marks ("\x1f<digits>\x1f").
inline std::vector<ImageMarkPart> split_image_mark_parts(std::string_view s) {
    std::vector<ImageMarkPart> out;
    std::string text;
    for (size_t i = 0, idx = 0, next = 0; i < s.size();) {
        if (s[i] == '\x1f' && i + 1 < s.size() && s[i + 1] == '\x1f') {
            text.append("\x1f\x1f", 2);
            i += 2;
            continue;
        }
        if (read_image_mark(s, i, idx, next)) {
            if (!text.empty()) out.push_back({false, std::move(text), 0}), text.clear();
            out.push_back({true, std::string(s.substr(i, next - i)), idx});
            i = next;
            continue;
        }
        text += s[i++];
    }
    if (!text.empty()) out.push_back({false, std::move(text), 0});
    return out;
}

}  // namespace tona::server
