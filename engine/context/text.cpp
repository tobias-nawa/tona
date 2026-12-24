// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/text.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <unordered_set>

namespace tona::context {

namespace {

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

void add_search_terms(std::vector<std::string>& sorted_terms, const std::vector<std::string>& words,
                      const TermOptions& opts) {
    if (words.empty()) return;
    std::string joined;
    for (const auto& w : words) joined += w + "\n";
    for (auto& t : terms(joined, opts)) {
        if (std::binary_search(sorted_terms.begin(), sorted_terms.end(), t)) continue;
        sorted_terms.push_back(kSearchMark + t);
    }
    std::sort(sorted_terms.begin(), sorted_terms.end());
    sorted_terms.erase(std::unique(sorted_terms.begin(), sorted_terms.end()), sorted_terms.end());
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

std::string current_request(const std::vector<Message>& msgs) {
    size_t from = msgs.size();
    while (from > 0 && !(msgs[from - 1].role == "user" && !msgs[from - 1].content.empty())) from--;
    std::string q;
    for (size_t i = from > 0 ? from - 1 : 0; i < msgs.size(); i++) q += transcript(msgs[i], 800);
    return clip(q, 3000);
}

std::vector<std::vector<std::string>> request_term_sets(const std::vector<Message>& msgs, const TermOptions& opts,
                                                        bool skip_newest) {
    constexpr size_t kRequestChars = 2000;  // a pasted log must not decide which words are common
    std::vector<std::vector<std::string>> out;
    size_t newest = msgs.size();
    while (skip_newest && newest > 0 && !(msgs[newest - 1].role == "user" && !msgs[newest - 1].content.empty()))
        newest--;
    for (size_t i = 0; i < msgs.size(); i++) {
        if (msgs[i].role != "user" || msgs[i].content.empty() || (skip_newest && i + 1 == newest)) continue;
        auto t = terms(clip(msgs[i].content, kRequestChars), opts);
        std::sort(t.begin(), t.end());
        t.erase(std::unique(t.begin(), t.end()), t.end());
        out.push_back(std::move(t));
    }
    return out;
}

}  // namespace tona::context
