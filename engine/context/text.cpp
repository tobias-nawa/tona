// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/text.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <unordered_set>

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

bool is_anchor_char(unsigned char c) {
    return std::isalnum(c) != 0 || c == '_' || c == '/' || c == '.' || c == '-' || c == ':';
}

struct AnchorShape {
    bool has_alpha = false;
    bool has_path = false;
    bool has_under = false;
    bool has_upper_mid = false;
    bool has_digit = false;
};

AnchorShape classify_anchor(std::string_view tok) {
    AnchorShape s;
    for (size_t i = 0; i < tok.size(); i++) {
        const unsigned char c = static_cast<unsigned char>(tok[i]);
        s.has_alpha = s.has_alpha || std::isalpha(c) != 0;
        s.has_digit = s.has_digit || std::isdigit(c) != 0;
        s.has_path = s.has_path || c == '/';
        s.has_under = s.has_under || c == '_';
        if (i > 0 && std::isupper(c) != 0 && std::islower(static_cast<unsigned char>(tok[i - 1])) != 0)
            s.has_upper_mid = true;
    }
    return s;
}

bool looks_like_anchor(std::string_view tok) {
    if (tok.size() < 4 || tok.size() > 120) return false;
    const AnchorShape s = classify_anchor(tok);
    if (!s.has_alpha) return false;
    if (s.has_path || s.has_under || s.has_upper_mid) return true;
    if (tok.starts_with("--")) return true;
    if (s.has_digit && tok.contains('-')) return true;
    return tok.contains('.') && (s.has_digit || tok.rfind('.') + 2 <= tok.size());
}

bool is_error_line(std::string_view line) {
    const std::string low = to_lower(line);
    for (const char* k : {"error:", "failed", "exception", "traceback", "keyerror", "valueerror", "panic"}) {
        if (low.contains(k)) return true;
    }
    return false;
}

std::string_view strip_punct(std::string_view tok) {
    while (!tok.empty() && (tok.front() == '.' || tok.front() == ':' || tok.front() == '/')) tok.remove_prefix(1);
    while (!tok.empty() && (tok.back() == '.' || tok.back() == ':' || tok.back() == '-')) tok.remove_suffix(1);
    return tok;
}

}  // namespace

uint64_t hash64(std::string_view data, uint64_t seed) {
    uint64_t h = seed;
    for (const unsigned char c : data) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t hash_message(const Message& m) {
    uint64_t h = hash64(m.role);
    h = hash64("|", h);
    h = hash64(m.content, h);
    h = hash64("|", h);
    h = hash64(m.call_id, h);
    for (const auto& c : m.calls) {
        h = hash64("|call:", h);
        h = hash64(c.name, h);
        h = hash64(":", h);
        h = hash64(c.args.dump(), h);
    }
    return h;
}

uint64_t prefix_hash(const std::vector<uint64_t>& hashes, size_t n) {
    uint64_t h = hash64("prefix");
    const size_t limit = std::min(n, hashes.size());
    for (size_t i = 0; i < limit; i++) {
        h = hash64(std::string_view(reinterpret_cast<const char*>(&hashes[i]), sizeof(uint64_t)), h);
    }
    return h;
}

size_t message_tokens(const Message& m, const TokenCounter& count) {
    size_t n = 6 + count(m.content);
    for (const auto& c : m.calls) n += 4 + count(c.name) + count(c.args.dump());
    return n;
}

std::string trim(std::string_view s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b])) != 0) b++;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])) != 0) e--;
    return std::string(s.substr(b, e - b));
}

std::string to_lower(std::string_view s) {
    std::string out(s);
    for (size_t i = 0; i < out.size(); i++) {
        const unsigned char c = static_cast<unsigned char>(out[i]);
        if (c == 0xC3U && i + 1 < out.size()) {
            // Fold UTF-8 Latin-1 uppercase letters (U+00C0..U+00DE, excluding U+00D7) to lowercase for DE/FR/ES/IT.
            const unsigned char next = static_cast<unsigned char>(out[i + 1]);
            if (next >= 0x80U && next <= 0x9EU && next != 0x97U) {
                out[i + 1] = static_cast<char>(next + 0x20U);
                i++;
                continue;
            }
        }
        out[i] = static_cast<char>(std::tolower(c));
    }
    return out;
}

std::vector<std::string> split_lines(std::string_view text) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t end = text.find('\n', pos);
        if (end == std::string_view::npos) end = text.size();
        out.emplace_back(text.substr(pos, end - pos));
        if (end == text.size()) break;
        pos = end + 1;
    }
    return out;
}

namespace {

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

std::vector<std::string> section_terms(const std::vector<Message>& msgs, size_t first, size_t last,
                                       const TermOptions& opts) {
    std::string text;
    for (size_t i = first; i < last && i < msgs.size(); i++) {
        text += msgs[i].content + "\n";
        for (const auto& c : msgs[i].calls) text += c.args.dump() + "\n";
    }
    std::vector<std::string> out = terms(text, opts);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::vector<std::string> anchors(std::string_view text, size_t max_anchors) {
    std::vector<std::string> out;
    std::unordered_set<std::string> seen;
    const auto add = [&](std::string tok) {
        if (out.size() >= max_anchors || tok.empty() || !seen.insert(tok).second) return;
        out.push_back(std::move(tok));
    };
    size_t i = 0;
    while (i < text.size() && out.size() < max_anchors) {
        while (i < text.size() && !is_anchor_char(static_cast<unsigned char>(text[i]))) i++;
        const size_t start = i;
        while (i < text.size() && is_anchor_char(static_cast<unsigned char>(text[i]))) i++;
        const std::string_view raw = strip_punct(text.substr(start, i - start));
        if (looks_like_anchor(raw)) add(std::string(raw));
    }
    for (const auto& line : split_lines(text)) {
        if (out.size() >= max_anchors) break;
        const std::string t = trim(line);
        if (t.size() > 8 && is_error_line(t)) add(clip(t, 160));
    }
    return out;
}

std::vector<std::string> call_paths(const ToolCall& c) {
    std::vector<std::string> out;
    if (!c.args.is_object()) return out;
    for (const char* k : {"file_path", "path", "filePath", "filename", "file", "notebook_path"}) {
        if (c.args.contains(k) && c.args[k].is_string()) {
            std::string p = trim(c.args[k].get<std::string>());
            if (!p.empty()) out.push_back(std::move(p));
        }
    }
    return out;
}

std::string clip(std::string_view s, size_t max_bytes) {
    if (s.size() <= max_bytes) return std::string(s);
    size_t k = max_bytes;
    while (k > 0 && (static_cast<unsigned char>(s[k]) & 0xc0U) == 0x80U) k--;
    return std::string(s.substr(0, k)) + "...";
}

std::string clip_middle(std::string_view s, size_t head_bytes, size_t tail_bytes) {
    if (s.size() <= head_bytes + tail_bytes + 40) return std::string(s);
    size_t h = head_bytes;
    size_t t = s.size() - tail_bytes;
    while (h > 0 && (static_cast<unsigned char>(s[h]) & 0xc0U) == 0x80U) h--;
    while (t < s.size() && (static_cast<unsigned char>(s[t]) & 0xc0U) == 0x80U) t++;
    return std::string(s.substr(0, h)) + "\n[... " + std::to_string(t - h) + " bytes omitted ...]\n" +
           std::string(s.substr(t));
}

std::string transcript(const Message& m, size_t result_chars) {
    const size_t head = result_chars * 2 / 3;
    const size_t tail = result_chars - head;
    std::string out;
    if (m.role == "tool") return "[result] " + clip_middle(m.content, head, tail) + "\n";
    if (!m.content.empty()) out += "[" + m.role + "] " + clip_middle(m.content, head, tail) + "\n";
    for (const auto& c : m.calls) {
        out += "[call] " + c.name + "(" + clip_middle(c.args.dump(), head, tail) + ")\n";
    }
    return out;
}

}  // namespace tona::context
