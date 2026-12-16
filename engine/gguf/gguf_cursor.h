// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Bounds-checked reader over the mapped GGUF header.
#pragma once

#include <cstdint>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>

namespace tona {

struct Cursor {
    const uint8_t* p;
    const uint8_t* end;
    const std::string& path;
    uint64_t meta_bytes = 0;  // RAM the parsed metadata arrays have claimed so far

    void need(uint64_t n) const {
        if ((uint64_t)(end - p) < n)
            throw std::runtime_error(std::format("{}: file ends in the middle of the header", path));
    }
    template <class T>
    T get() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        uint64_t n = get<uint64_t>();
        need(n);
        std::string s(reinterpret_cast<const char*>(p), n);
        p += n;
        return s;
    }
};

}  // namespace tona
