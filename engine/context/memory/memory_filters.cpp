// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/memory/memory_filters.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iterator>

#include "context/ledger/secrets.h"

namespace tona::context {

namespace {

// Length and first bits of a UTF-8 sequence from its lead byte; 0 for a byte that cannot lead one
size_t lead_length(unsigned char c, uint32_t& cp) {
    if (c < 0x80) return cp = c, 1;
    if ((c & 0xE0) == 0xC0) return cp = c & 0x1F, 2;
    if ((c & 0xF0) == 0xE0) return cp = c & 0x0F, 3;
    if ((c & 0xF8) == 0xF0) return cp = c & 0x07, 4;
    return 0;
}

// Decodes one UTF-8 sequence at `i`; returns false for an invalid one.
bool decode(std::string_view s, size_t& i, uint32_t& cp) {
    const size_t len = lead_length(static_cast<unsigned char>(s[i]), cp);
    if (len == 0 || i + len > s.size()) return false;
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

struct CodeRange {
    uint32_t lo, hi;
};

// Code points that draw nothing or change how text reads
constexpr CodeRange kHiddenRanges[] = {
    {0x007F, 0x009F},    // delete and the C1 controls
    {0x200B, 0x200F},    // zero-width space and joiners, direction marks
    {0x202A, 0x202E},    // bidirectional embeddings and overrides
    {0x2060, 0x206F},    // word joiner, invisible operators, bidirectional isolates
    {0xFE00, 0xFE0D},    // variation selectors (FE0E and FE0F belong to emoji)
    {0xFFF9, 0xFFFB},    // interlinear annotation
    {0xE0000, 0xE0FFF},  // tag characters and variation selector supplement
};

bool hidden_code_point(uint32_t cp) {
    if (cp < 0x20) return cp != '\n' && cp != '\t';
    if (cp == 0x00AD || cp == 0x061C || cp == 0x180E || cp == 0xFEFF) return true;
    return std::any_of(std::begin(kHiddenRanges), std::end(kHiddenRanges),
                       [cp](const CodeRange& r) { return cp >= r.lo && cp <= r.hi; });
}

}  // namespace

size_t utf8_length(std::string_view text) {
    size_t chars = 0;
    for (const char c : text) chars += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
    return chars;
}

bool text_too_long(std::string_view text) {
    return text.size() > kMemoryMaxTextBytes || utf8_length(text) > kMemoryMaxTextChars;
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

// A value of eight characters or more that has hyphens between words or a digit: a passphrase, not a plain word
bool looks_like_secret_value(std::string_view value) {
    const size_t hyphens = static_cast<size_t>(std::count(value.begin(), value.end(), '-'));
    const bool digit = value.find_first_of("0123456789") != std::string_view::npos;
    return value.size() >= 8 && (hyphens >= 2 || (digit && hyphens >= 1));
}

// The value after a secret word: past blanks, colons, equals signs, quotes and an "is" or "ist"
std::string_view value_after(const std::string& low, size_t i) {
    while (i < low.size() && (low[i] == ' ' || low[i] == ':' || low[i] == '=' || low[i] == '"')) i++;
    for (const std::string_view is : {"is ", "ist "})
        if (low.compare(i, is.size(), is) == 0) {
            i += is.size();
            break;
        }
    size_t e = i;
    while (e < low.size() && low[e] != ' ' && low[e] != ',' && low[e] != ';') e++;
    return std::string_view(low).substr(i, e - i);
}

// "the password is correct-horse-battery-staple": a secret word, "is" or "=", then a value that is no plain word
bool secret_stated_in_words(std::string_view text) {
    std::string low;
    for (const char c : text) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    for (const std::string_view name :
         {"password", "passwort", "passphrase", "passwd", "secret", "geheim", "token", "pin"}) {
        for (size_t at = low.find(name); at != std::string::npos; at = low.find(name, at + 1))
            if (looks_like_secret_value(value_after(low, at + name.size()))) return true;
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
