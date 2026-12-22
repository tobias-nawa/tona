// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/memory/memory_filters.h"

#include <algorithm>
#include <cctype>
#include <cstdint>

#include "context/secrets.h"

namespace tona::context {

namespace {

// Decodes one UTF-8 sequence at `i`; returns false for an invalid one.
bool decode(std::string_view s, size_t& i, uint32_t& cp) {
    const auto c = static_cast<unsigned char>(s[i]);
    size_t len = 1;
    if (c < 0x80) {
        cp = c;
    } else if ((c & 0xE0) == 0xC0) {
        len = 2, cp = c & 0x1F;
    } else if ((c & 0xF0) == 0xE0) {
        len = 3, cp = c & 0x0F;
    } else if ((c & 0xF8) == 0xF0) {
        len = 4, cp = c & 0x07;
    } else {
        return false;
    }
    if (i + len > s.size()) return false;
    for (size_t k = 1; k < len; k++) {
        const auto cc = static_cast<unsigned char>(s[i + k]);
        if ((cc & 0xC0) != 0x80) return false;
        cp = (cp << 6) | (cc & 0x3F);
    }
    const bool overlong = (len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000);
    if (overlong || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
    i += len;
    return true;
}

bool hidden_code_point(uint32_t cp) {
    if (cp < 0x20) return cp != '\n' && cp != '\t';
    if (cp >= 0x7F && cp <= 0x9F) return true;
    if (cp == 0x00AD || cp == 0x061C || cp == 0x180E || cp == 0xFEFF) return true;
    if (cp >= 0x200B && cp <= 0x200F) return true;    // zero-width space and joiners, direction marks
    if (cp >= 0x202A && cp <= 0x202E) return true;    // bidirectional embeddings and overrides
    if (cp >= 0x2060 && cp <= 0x206F) return true;    // word joiner, invisible operators, bidirectional isolates
    if (cp >= 0xFE00 && cp <= 0xFE0D) return true;    // variation selectors (FE0E and FE0F belong to emoji)
    if (cp >= 0xFFF9 && cp <= 0xFFFB) return true;    // interlinear annotation
    if (cp >= 0xE0000 && cp <= 0xE0FFF) return true;  // tag characters and variation selector supplement
    return false;
}

}  // namespace

bool text_too_long(std::string_view text) {
    if (text.size() > kMemoryMaxTextBytes) return true;
    size_t chars = 0;
    for (const char c : text) chars += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
    return chars > kMemoryMaxTextChars;
}

bool has_hidden_chars(std::string_view text) {
    size_t i = 0;
    while (i < text.size()) {
        uint32_t cp = 0;
        if (!decode(text, i, cp) || hidden_code_point(cp)) return true;
    }
    return false;
}

namespace {

// "the password is correct-horse-battery-staple": a secret word, "is" or "=", then a value that is no plain word
bool secret_stated_in_words(std::string_view text) {
    std::string low;
    for (const char c : text) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    for (const std::string_view name :
         {"password", "passwort", "passphrase", "passwd", "secret", "geheim", "token", "pin"}) {
        for (size_t at = low.find(name); at != std::string::npos; at = low.find(name, at + 1)) {
            size_t i = at + name.size();
            while (i < low.size() && (low[i] == ' ' || low[i] == ':' || low[i] == '=' || low[i] == '"')) i++;
            if (low.compare(i, 3, "is ") == 0) i += 3;
            if (low.compare(i, 4, "ist ") == 0) i += 4;
            size_t e = i;
            while (e < low.size() && low[e] != ' ' && low[e] != ',' && low[e] != ';') e++;
            const std::string_view value(low.data() + i, e - i);
            const size_t hyphens = static_cast<size_t>(std::count(value.begin(), value.end(), '-'));
            const bool digit = value.find_first_of("0123456789") != std::string_view::npos;
            if (value.size() >= 8 && (hyphens >= 2 || (digit && hyphens >= 1))) return true;
        }
    }
    return false;
}

}  // namespace

bool memory_text_has_secret(std::string_view text) { return contains_secret(text) || secret_stated_in_words(text); }

std::string clean_label(std::string_view text, size_t max_bytes) {
    if (has_hidden_chars(text)) return {};
    size_t cut = std::min(max_bytes, text.size());
    // Never cut inside a UTF-8 sequence: step back to the lead byte of the first byte that is left out
    while (cut > 0 && cut < text.size() && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) cut--;
    std::string out(text.substr(0, cut));
    return squeeze_blanks(out);
}

std::string squeeze_blanks(std::string_view text) {
    std::string out;
    bool space = true;
    for (const char c : text) {
        if (std::isspace(static_cast<unsigned char>(c)) != 0) {
            if (!space) out.push_back(' ');
            space = true;
        } else {
            out.push_back(c);
            space = false;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

}  // namespace tona::context
