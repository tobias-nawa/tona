// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The words of a text for recall (#1637): UTF-8 words of any script with case folding, identifier parts, light English
// stemming, character pairs for Han, kana and Thai, and the length and common start of words in code points.
#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

#include "context/text.h"

namespace tona::context {

namespace {

bool is_stop_word(std::string_view w) {
    static const std::unordered_set<std::string_view> kStop = {
        "the",  "and",   "for",   "that",  "this",   "with", "from", "have",  "has",    "had",   "are",  "was",
        "were", "will",  "would", "could", "should", "into", "onto", "about", "there",  "their", "then", "than",
        "they", "them",  "been",  "being", "also",   "just", "only", "more",  "most",   "some",  "such", "what",
        "when", "where", "which", "while", "your",   "ours", "here", "after", "before", "does",  "done", "each",
    };
    return kStop.contains(w);
}

bool ends_with(const std::string& w, std::string_view s) { return w.size() >= s.size() && w.ends_with(s); }

bool is_vowel(char c) { return std::strchr("aeiou", c) != nullptr; }

// Plural: ies to y, sses to ss, a final s unless it ends ss, us or is
void strip_plural(std::string& w) {
    if (w.size() >= 5 && ends_with(w, "ies")) {
        w.replace(w.size() - 3, 3, "y");
    } else if (w.size() >= 5 && ends_with(w, "sses")) {
        w.resize(w.size() - 2);
    } else if (w.size() >= 4 && w.back() == 's' && !ends_with(w, "ss") && !ends_with(w, "us") && !ends_with(w, "is")) {
        w.pop_back();
    }
}

// ing and ed (a doubled consonant before ing goes: running, run)
void strip_verb_ending(std::string& w) {
    if (w.size() >= 6 && ends_with(w, "ing")) {
        w.resize(w.size() - 3);
        const size_t n = w.size();
        if (n >= 3 && w[n - 1] == w[n - 2] && !is_vowel(w.back())) w.pop_back();
    } else if (w.size() >= 5 && ends_with(w, "ed")) {
        w.resize(w.size() - 2);
    }
}

// Light English stemmer: plural, ing, ed, final e. Both sides of a match go through it, so it only has to map the
// forms of one word to one string, not to a dictionary stem.
std::string stem_english(std::string w) {
    strip_plural(w);
    strip_verb_ending(w);
    if (w.size() >= 5 && w.back() == 'e') w.pop_back();
    return w;
}

// One UTF-8 code point at `i` (a stray byte counts as itself)
struct Cp {
    char32_t c = 0;
    size_t len = 1;
};

Cp decode(std::string_view s, size_t i) {
    const unsigned char b = static_cast<unsigned char>(s[i]);
    size_t len = 1;
    char32_t c = b;
    if (b >= 0xF0U) {
        len = 4;
        c = b & 0x07U;
    } else if (b >= 0xE0U) {
        len = 3;
        c = b & 0x0FU;
    } else if (b >= 0xC0U) {
        len = 2;
        c = b & 0x1FU;
    }
    if (len == 1 || i + len > s.size()) return {b, 1};
    for (size_t k = 1; k < len; k++) {
        const unsigned char n = static_cast<unsigned char>(s[i + k]);
        if ((n & 0xC0U) != 0x80U) return {b, 1};
        c = (c << 6) | (n & 0x3FU);
    }
    return {c, len};
}

void append_cp(std::string& out, char32_t c) {
    if (c < 0x80) {
        out.push_back(static_cast<char>(c));
    } else if (c < 0x800) {
        out.push_back(static_cast<char>(0xC0U | (c >> 6)));
        out.push_back(static_cast<char>(0x80U | (c & 0x3FU)));
    } else if (c < 0x10000) {
        out.push_back(static_cast<char>(0xE0U | (c >> 12)));
        out.push_back(static_cast<char>(0x80U | ((c >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (c & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (c >> 18)));
        out.push_back(static_cast<char>(0x80U | ((c >> 12) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((c >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (c & 0x3FU)));
    }
}

struct CpRange {
    char32_t lo;
    char32_t hi;
};

// Latin Extended-A holds upper and lower case in pairs: the capital is even, except in 0x139-0x148 and 0x179-0x17E
char32_t fold_latin_extended_a(char32_t c) {
    if (c == 0x130) return 'i';
    if (c == 0x138 || c == 0x149 || c == 0x17F) return c;
    const bool odd_upper = (c >= 0x139 && c <= 0x148) || (c >= 0x179 && c <= 0x17E);
    return (c % 2 == (odd_upper ? 1U : 0U)) ? c + 1 : c;
}

// Simple case folding for the scripts with case: Latin (Latin-1, Extended-A), Greek, Cyrillic. The Turkish dotted
// capital I folds to a plain i; other scripts stay as they are.
char32_t fold(char32_t c) {
    static constexpr CpRange kPlus20[] = {{0xC0, 0xD6}, {0xD8, 0xDE}, {0x391, 0x3A9}, {0x410, 0x42F}};
    if (c < 0x80) return static_cast<char32_t>(std::tolower(static_cast<int>(c)));
    for (const CpRange& r : kPlus20) {
        if (c >= r.lo && c <= r.hi) return c + 0x20;
    }
    if (c >= 0x400 && c <= 0x40F) return c + 0x50;
    return c >= 0x100 && c <= 0x17F ? fold_latin_extended_a(c) : c;
}

// Letters and marks of any script; punctuation, symbols and spaces beyond ASCII separate words
bool is_letter_cp(char32_t c) {
    static constexpr CpRange kNotLetter[] = {{0x80, 0xA9},     {0xAB, 0xB4},       {0xB6, 0xB9},     {0xBB, 0xBF},
                                             {0xD7, 0xD7},     {0xF7, 0xF7},       {0x2000, 0x2BFF}, {0x3000, 0x303F},
                                             {0xFE30, 0xFE4F}, {0xFF00, 0xFF0F},   {0xFF1A, 0xFF20}, {0xFF3B, 0xFF40},
                                             {0xFF5B, 0xFF65}, {0x1F000, 0x10FFFF}};
    if (c < 0x80) return std::isalnum(static_cast<int>(c)) != 0 || c == '_';
    for (const CpRange& r : kNotLetter) {
        if (c >= r.lo && c <= r.hi) return false;
    }
    return true;
}

// Han, kana and Thai are written without spaces: a run of them gives overlapping character pairs
bool is_spaceless(char32_t c) {
    return (c >= 0x3040 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) ||
           (c >= 0x0E00 && c <= 0x0E7F) || (c >= 0xF900 && c <= 0xFAFF);
}

std::string fold_utf8(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size();) {
        const Cp cp = decode(raw, i);
        append_cp(out, fold(cp.c));
        i += cp.len;
    }
    return out;
}

size_t cp_count(std::string_view w) {
    size_t n = 0;
    for (size_t i = 0; i < w.size(); n++) i += decode(w, i).len;
    return n;
}

std::string lower_word(std::string_view raw, bool utf8) {
    if (utf8) return fold_utf8(raw);
    std::string s(raw);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

// A word of the text: letters of one kind (spaceless script or not)
struct Run {
    std::string_view raw;
    bool spaceless = false;
};

std::vector<Run> word_runs(std::string_view text, bool utf8) {
    std::vector<Run> out;
    size_t i = 0;
    size_t start = 0;
    bool open = false;
    bool kind = false;
    const auto close = [&](size_t end) {
        if (open) out.push_back({text.substr(start, end - start), kind});
        open = false;
    };
    while (i < text.size()) {
        const Cp cp = utf8 ? decode(text, i) : Cp{static_cast<unsigned char>(text[i]), 1};
        const bool word = utf8 ? is_letter_cp(cp.c) : (cp.c < 0x80 && is_letter_cp(cp.c));
        const bool sp = utf8 && word && is_spaceless(cp.c);
        if (!word) {
            close(i);
        } else if (!open || sp != kind) {
            close(i);
            open = true;
            start = i;
            kind = sp;
        }
        i += cp.len;
    }
    close(text.size());
    return out;
}

// Overlapping pairs of the characters of a spaceless run (a single character stays as it is)
std::vector<std::string> char_pairs(std::string_view run) {
    std::vector<std::string_view> chars;
    for (size_t i = 0; i < run.size();) {
        const size_t len = decode(run, i).len;
        chars.push_back(run.substr(i, len));
        i += len;
    }
    std::vector<std::string> out;
    if (chars.size() == 1) out.emplace_back(chars[0]);
    for (size_t k = 0; k + 1 < chars.size(); k++) out.push_back(std::string(chars[k]) + std::string(chars[k + 1]));
    return out;
}

// Parts of an identifier: boundaries at '_', a lower-to-upper change and a letter-digit change
std::vector<std::string> identifier_parts(std::string_view raw, bool utf8) {
    std::vector<std::string> parts;
    std::string cur;
    const auto flush = [&] {
        if (!cur.empty()) parts.push_back(lower_word(cur, utf8));
        cur.clear();
    };
    for (size_t i = 0; i < raw.size(); i++) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c == '_') {
            flush();
            continue;
        }
        if (!cur.empty()) {
            const unsigned char p = static_cast<unsigned char>(cur.back());
            const bool camel = std::islower(p) != 0 && std::isupper(c) != 0;
            const bool digit = (std::isdigit(p) != 0) != (std::isdigit(c) != 0) && c < 0x80 && p < 0x80;
            if (camel || digit) flush();
        }
        cur.push_back(static_cast<char>(c));
    }
    flush();
    return parts;
}

}  // namespace

std::vector<std::string> terms(std::string_view text, const TermOptions& o) {
    std::vector<std::string> out;
    const auto emit = [&](std::string w) {
        if (cp_count(w) < 3 || is_stop_word(w)) return;
        const bool ascii = w.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos;
        out.push_back(o.stem && ascii ? stem_english(std::move(w)) : std::move(w));
    };
    for (const Run& run : word_runs(text, o.unicode)) {
        if (run.spaceless) {
            for (auto& pair : char_pairs(run.raw)) out.push_back(std::move(pair));
            continue;
        }
        emit(lower_word(run.raw, o.unicode));
        if (!o.split_identifiers) continue;
        const auto parts = identifier_parts(run.raw, o.unicode);
        if (parts.size() > 1)
            for (const auto& p : parts) emit(p);
    }
    return out;
}

size_t code_points(std::string_view w) { return cp_count(w); }

size_t common_start(std::string_view a, std::string_view b) {
    size_t i = 0;
    size_t n = 0;
    while (i < a.size() && i < b.size()) {
        const Cp x = decode(a, i);
        const Cp y = decode(b, i);
        if (x.c != y.c || x.len != y.len) break;
        i += x.len;
        n++;
    }
    return n;
}

std::vector<std::string> terms(std::string_view text) { return terms(text, TermOptions{}); }

}  // namespace tona::context
