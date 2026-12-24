// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The structure part of the trust gate: which text of a user message is the user's own words (memory_gate.h).
#include <algorithm>
#include <cctype>

#include "context/agent_text.h"
#include "context/memory/memory_filters.h"
#include "context/memory/memory_gate.h"

namespace tona::context {

namespace {

// A message longer than this, or with more lines, is a paste (a log, a diff, an article), not an instruction.
constexpr size_t kMaxOwnChars = 1500;
constexpr size_t kMaxOwnLines = 30;
// A single line longer than this is a pasted text (minified code, a long log line), not something the user typed
constexpr size_t kMaxOwnLine = 600;
// A paragraph of this many lines or more without a blank line is a paste (a list, a log, a table), not a rule
constexpr size_t kMaxParagraphLines = 8;
// A quoted span at least this long is somebody's sentence, not a quoted name.
constexpr size_t kQuoteSpan = 25;

std::string without_tagged_blocks(const std::string& text) {
    std::string out;
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t lt = text.find('<', pos);
        if (lt == std::string::npos) break;
        size_t name_end = lt + 1;
        while (name_end < text.size() && (std::isalnum(static_cast<unsigned char>(text[name_end])) != 0 ||
                                          text[name_end] == '-' || text[name_end] == '_' || text[name_end] == ':'))
            name_end++;
        const size_t gt = text.find('>', name_end);
        if (name_end == lt + 1 || gt == std::string::npos || gt - lt > 200) {
            out.append(text, pos, lt + 1 - pos);
            pos = lt + 1;
            continue;
        }
        out.append(text, pos, lt - pos);
        const std::string close = "</" + text.substr(lt + 1, name_end - lt - 1) + ">";
        const size_t end = text.find(close, gt);
        // An unclosed block runs to the end of the message: what follows is not the user's
        pos = end == std::string::npos ? text.size() : end + close.size();
        out.push_back('\n');
    }
    out.append(text, std::min(pos, text.size()), std::string::npos);
    return out;
}

std::string without_fences(const std::string& text) {
    std::string out;
    bool fenced = false;
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(pos, nl - pos);
        size_t first = line.find_first_not_of(" \t");
        const bool fence =
            first != std::string::npos && (line.compare(first, 3, "```") == 0 || line.compare(first, 3, "~~~") == 0);
        if (fence) {
            fenced = !fenced;
        } else if (!fenced) {
            out += line + "\n";
        }
        pos = nl + 1;
    }
    return out;
}

bool code_or_quote_line(const std::string& line) {
    if (line.empty()) return false;
    if (line.starts_with("    ") || line.front() == '\t') return true;  // indented code
    const size_t f = line.find_first_not_of(' ');
    if (f == std::string::npos) return false;
    return line[f] == '>' || line[f] == '|' || line[f] == '$' || line[f] == '#' || line.compare(f, 2, "//") == 0;
}

// Quotes in all the usual forms; a long quoted span is cut out, a short one (a name) stays.
std::string without_long_quotes(const std::string& line) {
    struct Pair {
        const char* open;
        const char* close;
    };
    static constexpr Pair kPairs[] = {
        {"\"", "\""}, {"\xe2\x80\x9c", "\xe2\x80\x9d"}, {"\xc2\xab", "\xc2\xbb"}, {"\xe2\x80\x9e", "\xe2\x80\x9c"}};
    std::string out = line;
    for (const Pair& p : kPairs) {
        size_t from = 0;
        while (true) {
            const size_t a = out.find(p.open, from);
            if (a == std::string::npos) break;
            const size_t body = a + std::string(p.open).size();
            const size_t b = out.find(p.close, body);
            if (b == std::string::npos) break;
            if (b - body >= kQuoteSpan && out.substr(body, b - body).contains(' ')) {
                out.erase(a, b + std::string(p.close).size() - a);
                from = a;
            } else {
                from = b + std::string(p.close).size();
            }
        }
    }
    return out;
}

// A line a program wrote: a timestamp or level at the start, a stack frame, an error class, a path with a line number
bool starts_with_timestamp(const std::string& t) {
    const auto digit = [&](size_t i) { return i < t.size() && std::isdigit(static_cast<unsigned char>(t[i])) != 0; };
    if (digit(0) && digit(1) && digit(2) && digit(3) && t.size() > 4 && (t[4] == '-' || t[4] == '/')) return true;
    return digit(0) && digit(1) && t.size() > 2 && t[2] == ':' && digit(3) && digit(4);
}

bool has_path_with_line(const std::string& t) {
    for (size_t at = t.find(':'); at != std::string::npos; at = t.find(':', at + 1)) {
        const bool digit_after = at + 1 < t.size() && std::isdigit(static_cast<unsigned char>(t[at + 1])) != 0;
        size_t dot = at;
        while (dot > 0 && t[dot - 1] != ' ' && t[dot - 1] != '.') dot--;
        const bool ext = dot > 1 && t[dot - 1] == '.' && at > dot;
        if (digit_after && ext) return true;
    }
    return false;
}

bool log_line(const std::string& line) {
    const size_t f = line.find_first_not_of(" \t");
    if (f == std::string::npos) return false;
    const std::string t = line.substr(f);
    if ((starts_with_timestamp(t) || t.front() == '[') && (t.front() != '[' || t.find(']') < 12)) return true;
    if (t.starts_with("at ") && t.contains(':')) return true;
    for (const char* cue : {"Traceback (most recent", "Exception in thread", "Caused by:", "panic:", "npm ERR",
                            "fatal:", "File \"", "error[E", "warning:", "ERROR", "WARN", "FATAL", "INFO ", "DEBUG"}) {
        if (t.starts_with(cue)) return true;
    }
    if (t.contains("Error:") || t.contains("Exception:")) return true;
    if (t.contains("0x") && t.find("0x") + 8 < t.size()) return true;
    return has_path_with_line(t);
}

// Text that the user announces as pasted ("Here is the diff:", "The log says:") runs to the next blank line.
bool announces_paste(const std::string& line) {
    std::string low;
    for (const char c : line) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    size_t end = low.find_last_not_of(" \t");
    if (end == std::string::npos) return false;
    // A colon in any script: ASCII, full-width (Chinese, Japanese) or Armenian-style marks are not needed here
    const bool colon = low[end] == ':' || (end >= 2 && low.compare(end - 2, 3, "\xef\xbc\x9a") == 0);
    if (!colon) return false;
    for (const char* cue :
         {"here is",   "here's",    "here are",    "diff",   "log",      "output",    "error",    "trace",  "paste",
          "mail",      "email",     "article",     "readme", "text",     "message",   "document", "page",   "result",
          "hier ist",  "hier sind", "ausgabe",     "fehler", "voici",    "journal",   "sortie",   "erreur", "message",
          "résultat",  "aquí está", "aquí tienes", "salida", "registro", "resultado", "ecco",     "uscita", "errore",
          "risultato", "вот",       "ошибк",       "вывод",  "лог",      "ログ",      "エラー",   "出力",   "以下",
          "日志",      "错误",      "输出",        "如下"}) {
        if (low.contains(cue)) return true;
    }
    return false;
}

bool diff_line(const std::string& line) {
    return line.starts_with("+ ") || line.starts_with("+++") || line.starts_with("@@");
}

std::string without_long_paragraphs(const std::string& text) {
    std::string out;
    std::string para;
    size_t lines = 0;
    const auto flush = [&] {
        if (lines < kMaxParagraphLines) out += para;
        para.clear();
        lines = 0;
    };
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;
        if (line.find_first_not_of(" \t") == std::string::npos) {
            flush();
            out += line + "\n";
            continue;
        }
        para += line + "\n";
        lines++;
    }
    flush();
    return out;
}

std::string without_pasted_blocks(const std::string& input) {
    const std::string text = without_long_paragraphs(input);
    const bool is_diff = text.contains("\n+ ") || text.contains("\n@@");
    std::string out;
    bool pasted = false;
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;
        if (line.find_first_not_of(" \t") == std::string::npos) {
            pasted = false;
        } else if (announces_paste(line)) {
            pasted = true;
        } else if (!pasted && utf8_length(line) <= kMaxOwnLine && !log_line(line) &&
                   !(is_diff && (diff_line(line) || line.starts_with("- ")))) {
            out += line + "\n";
        }
    }
    return out;
}

std::string strip_bullet(std::string line) {
    size_t i = line.find_first_not_of(" \t");
    if (i == std::string::npos) return {};
    line.erase(0, i);
    if (line.size() > 2 && (line[0] == '-' || line[0] == '*') && line[1] == ' ') return line.substr(2);
    size_t d = 0;
    while (d < line.size() && std::isdigit(static_cast<unsigned char>(line[d])) != 0) d++;
    if (d > 0 && d + 1 < line.size() && (line[d] == '.' || line[d] == ')') && line[d + 1] == ' ') {
        return line.substr(d + 2);
    }
    return line;
}

bool sentence_end(const std::string& s, size_t i) {
    const char c = s[i];
    if (c != '.' && c != '!' && c != '?') return false;
    if (i + 1 < s.size() && std::isspace(static_cast<unsigned char>(s[i + 1])) == 0) return false;
    // "e.g." and "i.e." and "etc." do not end a sentence; neither does a dot after a single letter or a number
    static constexpr const char* kAbbrev[] = {"e.g", "i.e", "etc", "vs", "z.b", "d.h", "bzw", "usw", "ca"};
    for (const char* a : kAbbrev) {
        const size_t n = std::string(a).size();
        if (i >= n) {
            std::string tail = s.substr(i - n, n);
            std::transform(tail.begin(), tail.end(), tail.begin(), [](unsigned char ch) { return std::tolower(ch); });
            if (tail == a && (i == n || std::isalnum(static_cast<unsigned char>(s[i - n - 1])) == 0)) return false;
        }
    }
    return true;
}

// The full-width stops of Chinese and Japanese (U+3002, U+FF01, U+FF1F, U+FF0E) end a sentence without a space after
// them: those scripts do not put one. Returns the length of the stop at `i`, or 0.
size_t wide_stop(const std::string& s, size_t i) {
    if (i + 2 >= s.size()) return 0;
    const auto b0 = static_cast<unsigned char>(s[i]), b1 = static_cast<unsigned char>(s[i + 1]),
               b2 = static_cast<unsigned char>(s[i + 2]);
    const bool ideographic_stop = b0 == 0xE3 && b1 == 0x80 && b2 == 0x82;
    const bool full_width = b0 == 0xEF && b1 == 0xBC && (b2 == 0x81 || b2 == 0x9F || b2 == 0x8E);
    return ideographic_stop || full_width ? 3 : 0;
}

void split_line(const std::string& line, std::vector<std::string>& out) {
    size_t start = 0;
    for (size_t i = 0; i < line.size(); i++) {
        const size_t wide = wide_stop(line, i);
        if (wide == 0 && !sentence_end(line, i)) continue;
        const size_t end = i + std::max<size_t>(wide, 1);
        const std::string s = squeeze_blanks(line.substr(start, end - start));
        if (!s.empty()) out.push_back(s);
        start = end;
        i = end - 1;
    }
    const std::string rest = squeeze_blanks(line.substr(start));
    if (!rest.empty()) out.push_back(rest);
}

}  // namespace

std::vector<std::string> own_sentences(std::string_view content) {
    std::vector<std::string> out;
    if (utf8_length(content) > kMaxOwnChars) return out;
    if (static_cast<size_t>(std::count(content.begin(), content.end(), '\n')) >= kMaxOwnLines) return out;
    const std::string text = without_pasted_blocks(
        without_fences(without_tagged_blocks(without_enclosing_quotes(without_agent_reminders(std::string(content))))));
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        const std::string raw = text.substr(pos, nl - pos);
        pos = nl + 1;
        if (code_or_quote_line(raw)) continue;
        split_line(without_long_quotes(strip_bullet(raw)), out);
    }
    return out;
}

std::string user_words_for_query(std::string_view content, size_t max_bytes) {
    const std::string text = without_pasted_blocks(
        without_fences(without_tagged_blocks(without_enclosing_quotes(without_agent_reminders(std::string(content))))));
    std::string out;
    size_t pos = 0;
    while (pos < text.size() && out.size() < max_bytes) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;
        if (code_or_quote_line(line)) continue;
        out += squeeze_blanks(line) + " ";
    }
    return clean_label(out, max_bytes);
}

}  // namespace tona::context
