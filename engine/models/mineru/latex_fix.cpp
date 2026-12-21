// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Ports of the post_process modules of mineru-vl-utils (OpenDataLab, Apache-2.0); see latex_fix.h.
#include "models/mineru/latex_fix.h"

#include <cctype>
#include <set>
#include <string_view>
#include <vector>

namespace tona::mineru {

namespace {

bool ws(char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }

std::string strip(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && ws(s[b])) ++b;
    while (e > b && ws(s[e - 1])) --e;
    return std::string(s.substr(b, e - b));
}

std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

// equation_delimeters.py
std::string strip_delimiters(const std::string& latex) {
    std::string s = strip(latex);
    if (s.starts_with("\\[")) s.erase(0, 2);
    if (s.ends_with("\\]")) s.erase(s.size() - 2);
    return strip(s);
}

// Position after a match of `\s*\{([^{}]|\{[^{}]*\})*\}` at pos, or npos
size_t match_braced(const std::string& s, size_t pos) {
    while (pos < s.size() && ws(s[pos])) ++pos;
    if (pos >= s.size() || s[pos] != '{') return std::string::npos;
    ++pos;
    while (pos < s.size()) {
        if (s[pos] == '}') return pos + 1;
        if (s[pos] == '{') {
            const size_t close = s.find_first_of("{}", pos + 1);
            if (close == std::string::npos || s[close] != '}') return std::string::npos;
            pos = close + 1;
        } else {
            ++pos;
        }
    }
    return std::string::npos;
}

// Position after `_\s*{..}\s*_\s*{..}` at pos, or npos
size_t match_double_subscript(const std::string& s, size_t pos) {
    if (s[pos] != '_') return std::string::npos;
    size_t p = match_braced(s, pos + 1);
    if (p == std::string::npos) return p;
    while (p < s.size() && ws(s[p])) ++p;
    if (p >= s.size() || s[p] != '_') return std::string::npos;
    return match_braced(s, p + 1);
}

// equation_double_subscript.py: drops "_{a}_{b}" pairs (a formula LaTeX would reject)
std::string drop_double_subscript(const std::string& latex) {
    std::string out;
    for (size_t i = 0; i < latex.size();) {
        const size_t end = latex[i] == '_' ? match_double_subscript(latex, i) : std::string::npos;
        if (end != std::string::npos) {
            i = end;
        } else {
            out += latex[i++];
        }
    }
    return out;
}

// equation_big.py: "\big{)}" to "\big)" for the sixteen size commands. Each group lists the text that follows the
// command, its replacement, and the commands it applies to as a bit set over kBigNames (the groups of the source do
// not cover every command, and this table keeps exactly what the source covers).
constexpr std::string_view kBigNames[16] = {"big", "bigl", "bigr", "bigm", "bigg", "biggl", "biggr", "biggm",
                                            "Big", "Bigl", "Bigr", "Bigm", "Bigg", "Biggl", "Biggr", "Biggm"};
struct BigRule {
    std::string_view from, to;
    unsigned names;
};
constexpr BigRule kBigRules[] = {
    {"{)}", ")", 0xffff},
    {"{(}", "(", 0xffff},
    {"{\\}}", "\\}", 0x7fff},
    {"{\\{}", "\\{", 0x7fff},
    {"{|}", "|", 0xffff},
    {"{\\|}", "\\|", 0xffff},
    {"{]}", "]", 0x5f5f},
    {"{[}", "[", 0x5f5f},
    {"{[}", "\\[", 0xa0a0},
    {"{]}", "\\]", 0xa0a0},
    {"{\\rangle}", "\\rangle ", 0x7fff},
    {"{\\langle}", "\\langle ", 0x7fff},
};

// Replaces `prefix + from` by `prefix + to`, and the same with a blank after the prefix
std::string replace_big(std::string latex, const std::string& prefix, std::string_view from, std::string_view to) {
    std::string find = prefix;
    find += from;
    std::string with = prefix;
    with += to;
    latex = replace_all(std::move(latex), find, with);
    find = prefix;
    find += ' ';
    find += from;
    return replace_all(std::move(latex), find, with);
}

std::string fix_big(std::string latex) {
    for (const BigRule& rule : kBigRules) {
        for (int n = 0; n < 16; ++n) {
            if (!(rule.names >> n & 1)) continue;
            std::string prefix = "\\";
            prefix += kBigNames[n];
            latex = replace_big(std::move(latex), prefix, rule.from, rule.to);
        }
    }
    return replace_all(std::move(latex), "\\bigtimes", "\\times");
}

// equation_unbalanced_braces.py: removes the braces that have no partner; "\{" and "\}" are not braces here
std::string drop_unbalanced_braces(const std::string& s) {
    std::vector<size_t> stack;
    std::set<size_t> unmatched;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '{' && s[i] != '}') continue;
        size_t backslashes = 0;
        for (size_t j = i; j > 0 && s[j - 1] == '\\'; --j) ++backslashes;
        if (backslashes % 2 == 1) continue;
        if (s[i] == '{') {
            stack.push_back(i);
        } else if (!stack.empty()) {
            stack.pop_back();
        } else {
            unmatched.insert(i);
        }
    }
    unmatched.insert(stack.begin(), stack.end());
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (!unmatched.contains(i)) out += s[i];
    }
    return out;
}

// \d, "-", en dash, ",", whitespace only: a number range such as [3-5] or [1, 2]
bool is_number_range(std::string_view s) {
    if (s.empty()) return false;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (std::isdigit(c) || c == '-' || c == ',' || ws(static_cast<char>(c))) {
            ++i;
        } else if (s.compare(i, 3, "\xE2\x80\x93") == 0) {
            i += 3;
        } else {
            return false;
        }
    }
    return true;
}

// text_display2inline.py: \[ x \] to \( x \) unless x is a number range (a citation such as [3-5])
std::string display_to_inline(const std::string& text) {
    std::string out;
    size_t i = 0;
    while (i < text.size()) {
        if (text.compare(i, 2, "\\[") == 0) {
            const size_t close = text.find("\\]", i + 2);
            if (close != std::string::npos) {
                const std::string inner = text.substr(i + 2, close - i - 2);
                out += is_number_range(inner) ? "\\[" + inner + "\\]" : "\\(" + inner + "\\)";
                i = close + 2;
                continue;
            }
        }
        out += text[i++];
    }
    return out;
}

bool is_letter(char c) { return std::isalpha(static_cast<unsigned char>(c)) != 0; }

// text_inline_spacing.py fix_macro_spacing: "\times x" for "\timesx" (a macro, one letter, then no letter)
std::string space_macros(std::string s) {
    static constexpr std::string_view kMacros[] = {"\\cong", "\\to", "\\times", "\\subset", "\\in"};
    static constexpr std::string_view kKnown[] = {"\\top", "\\int", "\\inf"};
    for (const std::string_view macro : kMacros) {
        std::string out;
        size_t i = 0;
        while (i < s.size()) {
            const size_t at = s.find(macro, i);
            if (at == std::string::npos) break;
            out.append(s, i, at - i);
            const size_t after = at + macro.size();
            bool fixed = false;
            if (after < s.size() && is_letter(s[after]) && (after + 1 >= s.size() || !is_letter(s[after + 1]))) {
                const std::string joined = std::string(macro) + s[after];
                bool known = false;
                for (const std::string_view k : kKnown) known = known || joined == k;
                out += known ? joined : std::string(macro) + " " + s[after];
                i = after + 1;
                fixed = true;
            }
            if (!fixed) {
                out.append(macro);
                i = after;
            }
        }
        out.append(s, i, std::string::npos);
        s = std::move(out);
    }
    return s;
}

// Calls fn(inner, whole) for each \( ... \) and keeps the rest; `min_inner` is the length the inner part needs
template <class Fn>
std::string map_inline_formulas(const std::string& text, size_t min_inner, Fn fn) {
    std::string out;
    size_t i = 0;
    while (i < text.size()) {
        if (text.compare(i, 2, "\\(") == 0) {
            const size_t close = text.find("\\)", i + 2 + min_inner);
            if (close != std::string::npos) {
                out += fn(text.substr(i + 2, close - i - 2));
                i = close + 2;
                continue;
            }
        }
        out += text[i++];
    }
    return out;
}

// text_move_underscores_outside.py: "___" blanks leave the formula
std::string move_underscores_out(const std::string& inner) {
    std::vector<std::string> parts;
    size_t i = 0, begin = 0;
    bool any_run = false;
    while (i < inner.size()) {
        if (inner[i] != '_') {
            ++i;
            continue;
        }
        size_t j = i;
        while (j < inner.size() && inner[j] == '_') ++j;
        if (j - i >= 3) {
            parts.push_back(inner.substr(begin, i - begin));
            parts.push_back(inner.substr(i, j - i));
            begin = j;
            any_run = true;
        }
        i = j;
    }
    if (!any_run) return "\\(" + inner + "\\)";
    parts.push_back(inner.substr(begin));
    std::string out;
    bool first = true;
    for (const std::string& part : parts) {
        const bool run = part.size() >= 3 && part.find_first_not_of('_') == std::string::npos;
        std::string piece;
        if (run) {
            piece = part;
        } else if (!strip(part).empty()) {
            piece = "\\(" + part + "\\)";
        } else {
            continue;
        }
        if (!first) out += ' ';
        out += piece;
        first = false;
    }
    return out;
}

}  // namespace

std::string fix_equation(const std::string& latex) {
    std::string s = strip_delimiters(latex);
    s = fix_left_right(s);
    s = drop_double_subscript(s);
    s = replace_all(std::move(s), "\\eqqcolon", "=:");
    s = replace_all(std::move(s), "\\coloneqq", ":=");
    s = fix_big(std::move(s));
    s = replace_all(std::move(s), "<", "< ");
    return drop_unbalanced_braces(s);
}

std::string fix_text_formulas(const std::string& text) {
    std::string s = display_to_inline(text);
    s = map_inline_formulas(s, 0, [](const std::string& inner) { return "\\(" + space_macros(inner) + "\\)"; });
    return map_inline_formulas(s, 1, move_underscores_out);
}

}  // namespace tona::mineru
