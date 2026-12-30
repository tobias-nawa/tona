// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Typed JSON field readers that return the fallback on missing keys or wrong types instead of throwing type_error.
#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

#include "third_party/nlohmann/json.hpp"

namespace tona::context {

inline std::string json_str(const nlohmann::json& obj, const char* key, std::string fallback = {}) {
    if (!obj.is_object()) return fallback;
    const auto it = obj.find(key);
    return (it != obj.end() && it->is_string()) ? it->get<std::string>() : fallback;
}

inline bool json_bool(const nlohmann::json& obj, const char* key, bool fallback = false) {
    if (!obj.is_object()) return fallback;
    const auto it = obj.find(key);
    return (it != obj.end() && it->is_boolean()) ? it->get<bool>() : fallback;
}

template <class Int>
inline Int json_unsigned(const nlohmann::json& val, Int fallback) {
    if (val.is_number_unsigned()) {
        const uint64_t v = val.get<uint64_t>();
        return v <= std::numeric_limits<Int>::max() ? static_cast<Int>(v) : fallback;
    }
    if (val.is_number_integer()) {
        const int64_t v = val.get<int64_t>();
        return (v >= 0 && static_cast<uint64_t>(v) <= std::numeric_limits<Int>::max()) ? static_cast<Int>(v) : fallback;
    }
    return fallback;
}

template <class Int>
inline Int json_signed(const nlohmann::json& val, Int fallback) {
    if (val.is_number_unsigned()) {
        const uint64_t v = val.get<uint64_t>();
        return v <= static_cast<uint64_t>(std::numeric_limits<Int>::max()) ? static_cast<Int>(v) : fallback;
    }
    if (val.is_number_integer()) {
        const int64_t v = val.get<int64_t>();
        if (v >= std::numeric_limits<Int>::min() && v <= std::numeric_limits<Int>::max()) return static_cast<Int>(v);
    }
    return fallback;
}

template <class Int>
inline Int json_int(const nlohmann::json& obj, const char* key, Int fallback = 0) {
    static_assert(std::is_integral_v<Int> && !std::is_same_v<Int, bool>);
    if (!obj.is_object()) return fallback;
    const auto it = obj.find(key);
    if (it == obj.end()) return fallback;
    if constexpr (std::is_unsigned_v<Int>) {
        return json_unsigned(*it, fallback);
    } else {
        return json_signed(*it, fallback);
    }
}

}  // namespace tona::context
