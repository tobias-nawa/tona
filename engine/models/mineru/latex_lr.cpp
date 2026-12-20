// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Port of equation_left_right.py of mineru-vl-utils (OpenDataLab, Apache-2.0): a formula with an unmatched \left or
// \right is repaired per array cell by adding "\right." or "\left.". The structure follows the source, including that
// it joins the parts of the formula without the blanks between them.
#include <algorithm>
#include <cctype>
#include <map>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "models/mineru/latex_fix.h"

namespace tona::mineru {

namespace {

constexpr std::string_view kLeft[] = {"\\left\\lbrace", "\\left\\lVert",  "\\left\\lvert", "\\left\\rvert",
                                      "\\left\\rVert",  "\\left\\vert",   "\\left\\Vert",  "\\left\\lfloor",
                                      "\\left\\lbrack", "\\left\\langle", "\\left|",       "\\left\\|",
                                      "\\left[",        "\\left]",        "\\left(",       "\\left)",
                                      "\\left\\{",      "\\left\\}",      "\\left.",       "\\left/"};
constexpr std::string_view kRight[] = {"\\right\\rbrace", "\\right\\lVert",  "\\right\\lvert", "\\right\\rvert",
                                       "\\right\\rVert",  "\\right\\vert",   "\\right\\Vert",  "\\right\\rfloor",
                                       "\\right\\rbrack", "\\right\\rangle", "\\right|",       "\\right\\|",
                                       "\\right]",        "\\right[",        "\\right)",       "\\right(",
                                       "\\right\\}",      "\\right\\{",      "\\right.",       "\\right/"};
// is_pair_left_right: the pairs the source accepts; "\left." and "\right." pair with everything
constexpr std::pair<std::string_view, std::string_view> kPairs[] = {{"\\left\\lbrace", "\\right\\rbrace"},
                                                                    {"\\left\\lVert", "\\right\\lVert"},
                                                                    {"\\left\\lvert", "\\right\\lvert"},
                                                                    {"\\left\\vert", "\\right\\vert"},
                                                                    {"\\left\\Vert", "\\right\\Vert"},
                                                                    {"\\left\\lfloor", "\\right\\rfloor"},
                                                                    {"\\left\\lbrack", "\\right\\rbrack"},
                                                                    {"\\left\\langle", "\\right\\rangle"},
                                                                    {"\\left|", "\\right|"},
                                                                    {"\\left\\|", "\\right\\|"},
                                                                    {"\\left[", "\\right]"},
                                                                    {"\\left]", "\\right["},
                                                                    {"\\left(", "\\right)"},
                                                                    {"\\left)", "\\right("},
                                                                    {"\\left\\{", "\\right\\}"},
                                                                    {"\\left\\}", "\\right\\{"},
                                                                    {"\\left/", "\\right/"}};

// Length of the \left... or \right... token at pos (the first one of the source's alternation), or 0
size_t token_at(const std::string& s, size_t pos, bool left, bool right) {
    if (s[pos] != '\\') return 0;
    if (left) {
        for (const std::string_view t : kLeft) {
            if (s.compare(pos, t.size(), t) == 0) return t.size();
        }
    }
    if (right) {
        for (const std::string_view t : kRight) {
            if (s.compare(pos, t.size(), t) == 0) return t.size();
        }
    }
    return 0;
}

int count_tokens(const std::string& s, bool left) {
    int n = 0;
    for (size_t i = 0; i < s.size();) {
        const size_t len = token_at(s, i, left, !left);
        n += len > 0;
        i += len > 0 ? len : 1;
    }
    return n;
}

bool is_valid_token(std::string_view t) {
    return std::find(std::begin(kLeft), std::end(kLeft), t) != std::end(kLeft) ||
           std::find(std::begin(kRight), std::end(kRight), t) != std::end(kRight);
}

bool is_pair(std::string_view l, std::string_view r) {
    for (const auto& [pl, pr] : kPairs) {
        if ((l == pl || l == "\\left.") && (r == pr || r == "\\right.")) return true;
    }
    return false;
}

size_t count_of(const std::string& s, std::string_view needle) {
    size_t n = 0;
    for (size_t p = s.find(needle); p != std::string::npos; p = s.find(needle, p + needle.size())) ++n;
    return n;
}

size_t skip_blanks(const std::string& s, size_t p) {
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    return p;
}

// Length of `\begin{array}\s*{[a-zA-Z\s]*}` at i, or 0 when the column spec is missing
size_t begin_array_len(const std::string& s, size_t i) {
    size_t p = skip_blanks(s, i + 13);
    if (p >= s.size() || s[p] != '{') return 0;
    ++p;
    while (p < s.size() &&
           (std::isalpha(static_cast<unsigned char>(s[p])) || std::isspace(static_cast<unsigned char>(s[p]))))
        ++p;
    return p < s.size() && s[p] == '}' ? p + 1 - i : 0;
}

// re.split(r"(\&|\\\\|\\begin{array}\s*{[a-zA-Z\s]*}|\\end{array})", s): the pieces and the delimiters, in order
std::vector<std::string> split_with_delimiters(const std::string& s) {
    std::vector<std::string> out;
    size_t begin = 0, i = 0;
    while (i < s.size()) {
        size_t len = 0;
        if (s[i] == '&') {
            len = 1;
        } else if (s.compare(i, 2, "\\\\") == 0) {
            len = 2;
        } else if (s.compare(i, 11, "\\end{array}") == 0) {
            len = 11;
        } else if (s.compare(i, 13, "\\begin{array}") == 0) {
            len = begin_array_len(s, i);
        }
        if (len == 0) {
            ++i;
            continue;
        }
        out.push_back(s.substr(begin, i - begin));
        out.push_back(s.substr(i, len));
        i += len;
        begin = i;
    }
    out.push_back(s.substr(begin));
    return out;
}

// re.split("(left-or-right token)", s)
std::vector<std::string> split_with_left_right(const std::string& s) {
    std::vector<std::string> out;
    size_t begin = 0, i = 0;
    while (i < s.size()) {
        const size_t len = token_at(s, i, true, true);
        if (len == 0) {
            ++i;
            continue;
        }
        out.push_back(s.substr(begin, i - begin));
        out.push_back(s.substr(i, len));
        i += len;
        begin = i;
    }
    out.push_back(s.substr(begin));
    return out;
}

std::string strip(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

struct Array {
    int tag, start, end;
    std::vector<int> inside;
};

std::optional<std::vector<Array>> tag_array(const std::vector<std::string>& nodes) {
    std::vector<std::pair<int, int>> stack;  // tag, start
    std::vector<Array> arrays;
    int tag = 0;
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
        if (nodes[i].contains("\\begin{array}")) {
            stack.emplace_back(++tag, i);
        } else if (nodes[i] == "\\end{array}") {
            if (stack.empty()) return std::nullopt;
            arrays.push_back({stack.back().first, stack.back().second, i, {}});
            stack.pop_back();
        }
    }
    if (!stack.empty()) return std::nullopt;
    for (Array& a : arrays) {
        for (const Array& b : arrays) {
            if (&a != &b && a.start < b.start && a.end > b.end) a.inside.push_back(b.tag);
        }
    }
    return arrays;
}

using Tag = std::optional<std::pair<int, int>>;  // array tag and cell index

std::vector<Tag> tag_elements(const std::vector<std::string>& nodes, const std::vector<Array>& arrays) {
    if (arrays.empty()) return {Tag{}};
    std::map<int, const Array*> by_tag;
    for (const Array& a : arrays) by_tag[a.tag] = &a;
    std::vector<Tag> result(nodes.size());
    for (const Array& arr : arrays) {
        std::vector<bool> masked(nodes.size(), false);
        for (const int t : arr.inside) {
            for (int i = by_tag[t]->start; i <= by_tag[t]->end; ++i) masked[i] = true;
        }
        int element = 0;
        for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
            if (masked[i] || i < arr.start || i > arr.end) continue;
            if (nodes[i] == "&" || nodes[i] == "\\\\") {
                ++element;
            } else if (!result[i]) {
                result[i] = std::make_pair(arr.tag, element);
            }
        }
    }
    return result;
}

bool is_structure(const std::string& n) {
    return n == "&" || n == "\\\\" || n.contains("\\begin{array}") || n.contains("\\end{array}");
}

// left_right_match: the tokens that stay unpaired, with their (piece, token) position
std::vector<std::pair<std::string, std::pair<size_t, size_t>>> unmatched(
    const std::vector<std::vector<std::string>>& spans) {
    std::vector<std::pair<std::string, std::pair<size_t, size_t>>> stack;
    for (size_t si = 0; si < spans.size(); ++si) {
        for (size_t ti = 0; ti < spans[si].size(); ++ti) {
            const std::string& token = spans[si][ti];
            if (!is_valid_token(token)) continue;
            if (!stack.empty() && is_pair(stack.back().first, token)) {
                stack.pop_back();
            } else {
                stack.push_back({token, {si, ti}});
            }
        }
    }
    return stack;
}

void repair_span(std::vector<std::string>& nodes, const std::vector<size_t>& idx) {
    int left = 0, right = 0;
    for (const size_t i : idx) {
        left += count_tokens(nodes[i], true);
        right += count_tokens(nodes[i], false);
    }
    if (left == right) return;
    std::vector<std::vector<std::string>> parts;
    for (const size_t i : idx) {
        std::vector<std::string> kept;
        for (std::string& p : split_with_left_right(nodes[i])) {
            if (!strip(p).empty()) kept.push_back(std::move(p));
        }
        parts.push_back(std::move(kept));
    }
    for (const auto& [token, pos] : unmatched(parts)) {
        std::string& t = parts[pos.first][pos.second];
        if (token.contains("\\left")) {
            t += " \\right.";
        } else if (token.contains("\\right")) {
            t.insert(0, "\\left. ");
        }
    }
    for (size_t k = 0; k < idx.size(); ++k) {
        std::string joined;
        for (const std::string& p : parts[k]) joined += p;
        nodes[idx[k]] = std::move(joined);
    }
}

// A \left or \right that is not a known token (for example with a blank before the delimiter) stops the repair
bool has_unknown_delimiter(const std::string& latex) {
    for (size_t p = latex.find('\\'); p != std::string::npos; p = latex.find('\\', p + 1)) {
        for (const std::string_view w : {std::string_view("\\left"), std::string_view("\\right")}) {
            if (latex.compare(p, w.size(), w) != 0) continue;
            const size_t after = p + w.size();
            const bool word_continues = after < latex.size() && std::isalpha(static_cast<unsigned char>(latex[after]));
            if (!word_continues && token_at(latex, p, true, true) == 0) return true;
        }
    }
    return false;
}

}  // namespace

std::string fix_left_right(const std::string& latex) {
    if (count_tokens(latex, true) == count_tokens(latex, false)) return latex;
    if (count_of(latex, "\\begin{array}") != count_of(latex, "\\end{array}")) return latex;
    if (has_unknown_delimiter(latex)) return latex;
    std::vector<std::string> nodes;
    for (std::string& n : split_with_delimiters(strip(latex))) {
        if (!n.empty()) nodes.push_back(strip(n));
    }
    auto arrays = tag_array(nodes);
    if (!arrays) return latex;
    std::stable_sort(arrays->begin(), arrays->end(),
                     [](const Array& a, const Array& b) { return a.inside.size() > b.inside.size(); });
    const std::vector<Tag> tags = tag_elements(nodes, *arrays);
    // The source only looks at as many nodes as there are tags (one when the formula holds no array)
    std::vector<Tag> distinct;
    for (size_t i = 0; i < tags.size(); ++i) {
        if (!is_structure(nodes[i]) && std::find(distinct.begin(), distinct.end(), tags[i]) == distinct.end()) {
            distinct.push_back(tags[i]);
        }
    }
    std::vector<std::string> fixed = nodes;
    for (const Tag& span : distinct) {
        std::vector<size_t> idx;
        for (size_t i = 0; i < tags.size(); ++i) {
            if (!is_structure(nodes[i]) && tags[i] == span) idx.push_back(i);
        }
        repair_span(fixed, idx);
    }
    std::string out;
    for (const std::string& n : fixed) out += n;
    return out;
}

}  // namespace tona::mineru
