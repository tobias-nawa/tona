// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Depth-bounded JSON parsing helpers to prevent stack overflow on untrusted nested inputs.
#pragma once

#include <algorithm>
#include <stdexcept>
#include <string_view>

#include "third_party/nlohmann/json.hpp"

namespace tona {

inline constexpr int kMaxJsonNestingDepth = 64;

// Iterative O(N) check that raw JSON text does not nest objects/arrays deeper than max_depth (ignores braces inside
// string literals). Run before nlohmann::json::parse to prevent stack overflow on small thread stacks.
inline bool check_json_depth(std::string_view text, int max_depth = kMaxJsonNestingDepth) {
    if (max_depth < 0) return false;
    int depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (const char c : text) {
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            if (++depth > max_depth) return false;
        } else if (c == '}' || c == ']') {
            depth = std::max(0, depth - 1);
        }
    }
    return true;
}

// Non-throwing JSON parse guarded by check_json_depth; returns discarded json on depth violation or parse error.
template <class Json = nlohmann::json>
inline Json safe_json_parse(std::string_view text, int max_depth = kMaxJsonNestingDepth) {
    if (!check_json_depth(text, max_depth)) return Json(Json::value_t::discarded);
    return Json::parse(text.begin(), text.end(), nullptr, false);
}

// Throwing JSON parse guarded by check_json_depth; throws std::invalid_argument when nesting exceeds max_depth.
template <class Json = nlohmann::json>
inline Json safe_json_parse_or_throw(std::string_view text, int max_depth = kMaxJsonNestingDepth) {
    if (!check_json_depth(text, max_depth)) throw std::invalid_argument("JSON nesting exceeds maximum allowed depth");
    return Json::parse(text.begin(), text.end());
}

}  // namespace tona
