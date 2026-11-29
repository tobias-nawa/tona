#include "context/text.h"

#include <algorithm>
#include <cctype>
#include <unordered_set>

namespace tona::context {

uint64_t hash64(std::string_view s, uint64_t seed) {
    uint64_t h = seed;
    for (const unsigned char c : s) h = (h ^ c) * 1099511628211ULL;
    return h;
}

uint64_t hash_message(const Message& m) {
    uint64_t h = hash64(m.role);
    h = hash64(m.content, h);
    for (const auto& c : m.calls) h = hash64(c.args.dump(), hash64(c.name, h));
    return h;
}

namespace {

bool word_char(unsigned char c) { return std::isalnum(c) || c == '_' || c >= 0x80; }

bool path_char(unsigned char c) { return word_char(c) || c == '/' || c == '.' || c == '-' || c == '~'; }

bool has_inner_capital(std::string_view w) {
    for (size_t i = 1; i < w.size(); i++)
        if (std::isupper((unsigned char)w[i]) && std::islower((unsigned char)w[i - 1])) return true;
    return false;
}

bool all_digits(std::string_view w) {
    return std::all_of(w.begin(), w.end(), [](unsigned char c) { return std::isdigit(c); });
}

// "a/b.c", "./x", "src/y": a slash with a name on both sides, or a dot with a short extension
bool looks_like_path(std::string_view w) {
    if (w.size() < 3 || w.size() > 200) return false;
    const size_t slash = w.find('/');
    if (slash != std::string_view::npos && slash > 0 && slash + 1 < w.size()) return true;
    const size_t dot = w.rfind('.');
    return dot != std::string_view::npos && dot > 0 && w.size() - dot - 1 >= 1 && w.size() - dot - 1 <= 5 &&
           std::isalpha((unsigned char)w[dot + 1]);
}

bool looks_like_symbol(std::string_view w) {
    if (w.size() < 5 || w.size() > 80 || all_digits(w)) return false;
    return w.find('_') != std::string_view::npos || has_inner_capital(w) || w.find("::") != std::string_view::npos;
}

// "src/a.cpp:12:5" names the file; "std::vector" keeps its "::"
std::string trim_path(std::string_view w) {
    for (size_t i = 0; i + 1 < w.size(); i++)
        if (w[i] == ':' && std::isdigit((unsigned char)w[i + 1])) {
            w = w.substr(0, i);
            break;
        }
    while (!w.empty() && (w.back() == '.' || w.back() == ',' || w.back() == ':' || w.back() == '-')) w.remove_suffix(1);
    return std::string(w);
}

bool error_line(std::string_view line) {
    static const char* const keys[] = {"error",  "Error", "ERROR",     "failed",
                                       "FAILED", "panic", "Traceback", "exception"};
    return std::any_of(std::begin(keys), std::end(keys),
                       [&](const char* k) { return line.find(k) != std::string_view::npos; });
}

// Splits at white space and quotes; the pieces are candidates for paths and symbols
void scan_tokens(std::string_view text, const std::function<void(std::string_view)>& f) {
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && !path_char((unsigned char)text[i]) && text[i] != ':') i++;
        const size_t b = i;
        while (i < text.size() && (path_char((unsigned char)text[i]) || text[i] == ':')) i++;
        if (i > b) f(text.substr(b, i - b));
    }
}

}  // namespace

std::vector<std::string> terms(std::string_view text) {
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&] {
        if (cur.size() > 1 && !all_digits(cur)) out.push_back(cur);
        cur.clear();
    };
    for (const unsigned char c : text) {
        if (word_char(c))
            cur += (char)std::tolower(c);
        else
            flush();
    }
    flush();
    return out;
}

std::vector<std::string> anchors(std::string_view text, size_t max) {
    std::vector<std::string> out;
    std::unordered_set<std::string> seen;
    auto add = [&](std::string s) {
        if (out.size() < max && !s.empty() && seen.insert(s).second) out.push_back(std::move(s));
    };
    scan_tokens(text, [&](std::string_view w) {
        const std::string p = trim_path(w);
        if (looks_like_path(p))
            add(p);
        else if (looks_like_symbol(p))
            add(p);
    });
    size_t pos = 0;
    while (pos < text.size() && out.size() < max) {
        size_t e = text.find('\n', pos);
        if (e == std::string_view::npos) e = text.size();
        const std::string_view line = text.substr(pos, e - pos);
        if (line.size() > 8 && error_line(line)) add(clip(line, 160));
        pos = e + 1;
    }
    return out;
}

std::vector<std::string> call_paths(const server::ToolCall& c) {
    std::vector<std::string> out;
    if (!c.args.is_object()) return out;
    for (const char* k : {"file_path", "path", "filePath", "filename", "file", "notebook_path"})
        if (c.args.contains(k) && c.args[k].is_string()) out.push_back(c.args[k].get<std::string>());
    return out;
}

std::string clip(std::string_view s, size_t n) {
    if (s.size() <= n) return std::string(s);
    size_t k = n;
    while (k > 0 && ((unsigned char)s[k] & 0xc0) == 0x80) k--;
    return std::string(s.substr(0, k)) + "...";
}

std::string clip_middle(std::string_view s, size_t head, size_t tail) {
    if (s.size() <= head + tail + 40) return std::string(s);
    size_t h = head, t = s.size() - tail;
    while (h > 0 && ((unsigned char)s[h] & 0xc0) == 0x80) h--;
    while (t < s.size() && ((unsigned char)s[t] & 0xc0) == 0x80) t++;
    return std::string(s.substr(0, h)) + "\n[... " + std::to_string(t - h) + " bytes left out ...]\n" +
           std::string(s.substr(t));
}

std::string transcript(const Message& m, size_t result_chars) {
    const size_t head = result_chars * 2 / 3, tail = result_chars - head;
    std::string out;
    if (m.role == "tool") return "[result] " + clip_middle(m.content, head, tail) + "\n";
    if (!m.content.empty()) out += "[" + m.role + "] " + clip_middle(m.content, head, tail) + "\n";
    for (const auto& c : m.calls) out += "[call] " + c.name + "(" + clip_middle(c.args.dump(), head, tail) + ")\n";
    return out;
}

}  // namespace tona::context
