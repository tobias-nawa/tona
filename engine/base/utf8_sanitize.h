// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Valid UTF-8 for JSON bodies: client headers and GGUF metadata carry arbitrary bytes, and a strict json dump throws on
// them
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace tona::server {

// Length of the well-formed UTF-8 sequence at s[i] (RFC 3629: no overlongs, surrogates, or values past U+10FFFF), else
// 0
inline size_t utf8_len_at(std::string_view s, size_t i) {
    const auto b = [&](size_t k) { return static_cast<unsigned char>(s[i + k]); };
    const unsigned char c = b(0);
    if (c < 0x80) return 1;
    if (c < 0xC2 || c > 0xF4) return 0;
    const size_t need = c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    if (i + need > s.size()) return 0;
    for (size_t k = 1; k < need; k++)
        if ((b(k) & 0xC0) != 0x80) return 0;
    // Second-byte range per lead byte rules out overlongs, surrogates, and values past U+10FFFF
    const unsigned char lo = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80;
    const unsigned char hi = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
    return b(1) >= lo && b(1) <= hi ? need : 0;
}

inline std::string sanitize_utf8(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        const size_t n = utf8_len_at(text, i);
        if (n == 0) {
            out += "\xEF\xBF\xBD";
            i++;
        } else {
            out.append(text.substr(i, n));
            i += n;
        }
    }
    return out;
}

}  // namespace tona::server
