// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Port of otsl2html.py of mineru-vl-utils (OpenDataLab, Apache-2.0, derived from docling-core, MIT).
#include "models/mineru/otsl.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace tona::mineru {

namespace {

constexpr std::string_view kNl = "<nl>", kFcel = "<fcel>", kEcel = "<ecel>", kLcel = "<lcel>", kUcel = "<ucel>",
                           kXcel = "<xcel>";
constexpr std::array<std::string_view, 6> kTokens = {kNl, kFcel, kEcel, kLcel, kUcel, kXcel};

bool is_token(std::string_view s) { return std::find(kTokens.begin(), kTokens.end(), s) != kTokens.end(); }

bool blank(std::string_view s) {
    return std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c) != 0; });
}

std::string strip(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

// The tokens, and the tokens with the non-blank text between them (re.split with a capture group, blanks dropped)
void split_tokens(const std::string& s, std::vector<std::string>& tokens, std::vector<std::string>& mixed) {
    size_t pos = 0, text_begin = 0;
    while (pos < s.size()) {
        std::string_view hit;
        if (s[pos] == '<') {
            for (const std::string_view t : kTokens) {
                if (s.compare(pos, t.size(), t) == 0) {
                    hit = t;
                    break;
                }
            }
        }
        if (hit.empty()) {
            ++pos;
            continue;
        }
        const std::string_view text = std::string_view(s).substr(text_begin, pos - text_begin);
        if (!blank(text)) mixed.emplace_back(text);
        tokens.emplace_back(hit);
        mixed.emplace_back(hit);
        pos += hit.size();
        text_begin = pos;
    }
    const std::string_view tail = std::string_view(s).substr(text_begin);
    if (!blank(tail)) mixed.emplace_back(tail);
}

struct Cell {
    std::string text;
    int row_span = 1, col_span = 1;
    int r0 = 0, c0 = 0;
};

using Rows = std::vector<std::vector<std::string>>;

// Rows of tokens between <nl>; empty rows vanish (itertools.groupby), short rows are padded with <ecel>
Rows split_rows(const std::vector<std::string>& tokens) {
    Rows rows;
    bool open = false;
    for (const std::string& t : tokens) {
        if (t == kNl) {
            open = false;
            continue;
        }
        if (!open) rows.emplace_back();
        open = true;
        rows.back().push_back(t);
    }
    size_t cols = 0;
    for (const auto& r : rows) cols = std::max(cols, r.size());
    for (auto& r : rows) r.resize(cols, std::string(kEcel));
    return rows;
}

// The texts again, with the padding tokens inserted and a <nl> after every row
std::vector<std::string> rebuild_texts(const std::vector<std::string>& texts, const Rows& rows) {
    std::vector<std::string> out;
    size_t idx = 0;
    for (const auto& row : rows) {
        for (const std::string& token : row) {
            out.push_back(token);
            if (idx < texts.size() && texts[idx] == token) {
                ++idx;
                if (idx < texts.size() && !is_token(texts[idx])) out.push_back(texts[idx++]);
            }
        }
        out.emplace_back(kNl);
        if (idx < texts.size() && texts[idx] == kNl) ++idx;
    }
    return out;
}

int count_right(const Rows& rows, size_t c, size_t r, std::string_view a, std::string_view b) {
    int span = 0;
    while (rows[r][c] == a || rows[r][c] == b) {
        ++c;
        ++span;
        if (c >= rows[r].size()) return span;
    }
    return span;
}

int count_down(const Rows& rows, size_t c, size_t r, std::string_view a, std::string_view b) {
    int span = 0;
    while (rows[r][c] == a || rows[r][c] == b) {
        ++r;
        ++span;
        if (r >= rows.size()) return span;
    }
    return span;
}

// The cell that starts at texts[i] (an <fcel> or <ecel>) in row r and column c, with the spans the next tokens give it
Cell make_cell(const std::vector<std::string>& texts, size_t i, const Rows& rows, size_t r, size_t c) {
    Cell cell;
    cell.r0 = static_cast<int>(r);
    cell.c0 = static_cast<int>(c);
    size_t right_offset = 1;
    if (texts[i] != kEcel && i + 1 < texts.size() && !is_token(texts[i + 1])) {
        cell.text = strip(texts[i + 1]);
        right_offset = 2;
    }
    const std::string next_right = i + right_offset < texts.size() ? texts[i + right_offset] : "";
    const std::string next_bottom = r + 1 < rows.size() && c < rows[r + 1].size() ? rows[r + 1][c] : "";
    if (next_right == kLcel || next_right == kXcel) cell.col_span += count_right(rows, c + 1, r, kLcel, kXcel);
    if (next_bottom == kUcel || next_bottom == kXcel) cell.row_span += count_down(rows, c, r + 1, kUcel, kXcel);
    return cell;
}

std::vector<Cell> parse_cells(const std::vector<std::string>& texts, const Rows& rows) {
    std::vector<Cell> cells;
    size_t r = 0, c = 0;
    for (size_t i = 0; i < texts.size(); ++i) {
        const std::string& t = texts[i];
        if (t == kFcel || t == kEcel) cells.push_back(make_cell(texts, i, rows, r, c));
        if (t == kNl) {
            ++r;
            c = 0;
        } else if (is_token(t)) {
            ++c;
        }
    }
    return cells;
}

// html.escape(s, quote=True)
std::string html_escape(const std::string& s) {
    std::string out;
    for (const char ch : s) {
        switch (ch) {
            case '&':
                out += "&amp;";
                break;
            case '<':
                out += "&lt;";
                break;
            case '>':
                out += "&gt;";
                break;
            case '"':
                out += "&quot;";
                break;
            case '\'':
                out += "&#x27;";
                break;
            default:
                out += ch;
        }
    }
    return out;
}

std::string export_html(const std::vector<Cell>& cells, int nrows, int ncols) {
    if (cells.empty()) return "";
    // The grid points each position at the cell that covers it; later cells overwrite earlier ones. -1: an empty cell.
    std::vector<int> grid(static_cast<size_t>(nrows) * ncols, -1);
    for (size_t k = 0; k < cells.size(); ++k) {
        const Cell& cell = cells[k];
        for (int i = std::min(cell.r0, nrows); i < std::min(cell.r0 + cell.row_span, nrows); ++i) {
            for (int j = std::min(cell.c0, ncols); j < std::min(cell.c0 + cell.col_span, ncols); ++j) {
                grid[static_cast<size_t>(i) * ncols + j] = static_cast<int>(k);
            }
        }
    }
    std::string out = "<table>";
    for (int i = 0; i < nrows; ++i) {
        out += "<tr>";
        for (int j = 0; j < ncols; ++j) {
            const int k = grid[static_cast<size_t>(i) * ncols + j];
            if (k < 0) {
                out += "<td></td>";
                continue;
            }
            const Cell& cell = cells[static_cast<size_t>(k)];
            if (cell.r0 != i || cell.c0 != j) continue;
            out += "<td";
            if (cell.row_span > 1) out += " rowspan=\"" + std::to_string(cell.row_span) + "\"";
            if (cell.col_span > 1) out += " colspan=\"" + std::to_string(cell.col_span) + "\"";
            out += ">" + html_escape(cell.text) + "</td>";
        }
        out += "</tr>";
    }
    return out + "</table>";
}

}  // namespace

std::string otsl_to_html(const std::string& otsl) {
    if (otsl.starts_with("<table") && otsl.ends_with("</table>")) return otsl;
    std::vector<std::string> tokens, mixed;
    split_tokens(otsl, tokens, mixed);
    const Rows rows = split_rows(tokens);
    const std::vector<std::string> texts = rebuild_texts(mixed, rows);
    const std::vector<Cell> cells = parse_cells(texts, rows);
    const int ncols = rows.empty() ? 0 : static_cast<int>(rows[0].size());
    return export_html(cells, static_cast<int>(rows.size()), ncols);
}

namespace {

std::string html_unescape(const std::string& s) {
    static const std::pair<std::string_view, char> kEntities[] = {{"&lt;", '<'},    {"&gt;", '>'},   {"&quot;", '"'},
                                                                  {"&#x27;", '\''}, {"&#39;", '\''}, {"&amp;", '&'}};
    std::string out;
    for (size_t i = 0; i < s.size();) {
        bool hit = false;
        if (s[i] == '&') {
            for (const auto& [name, ch] : kEntities) {
                if (s.compare(i, name.size(), name) == 0) {
                    out += ch;
                    i += name.size();
                    hit = true;
                    break;
                }
            }
        }
        if (!hit) out += s[i++];
    }
    return out;
}

struct MdCell {
    std::string text;
    int rowspan = 1, colspan = 1;
};

int attr_int(const std::string& tag, const std::string& name) {
    const size_t p = tag.find(name + "=\"");
    return p == std::string::npos
               ? 1
               : static_cast<int>(std::max(1L, std::strtol(tag.c_str() + p + name.size() + 2, nullptr, 10)));
}

std::vector<std::vector<MdCell>> parse_html_rows(const std::string& html) {
    std::vector<std::vector<MdCell>> rows;
    size_t pos = 0;
    while ((pos = html.find("<tr>", pos)) != std::string::npos) {
        const size_t end = html.find("</tr>", pos);
        if (end == std::string::npos) break;
        rows.emplace_back();
        size_t c = pos + 4;
        while ((c = html.find("<td", c)) != std::string::npos && c < end) {
            const size_t tag_end = html.find('>', c);
            const size_t close = html.find("</td>", tag_end);
            if (tag_end == std::string::npos || close == std::string::npos) break;
            const std::string tag = html.substr(c, tag_end - c);
            rows.back().push_back({html_unescape(html.substr(tag_end + 1, close - tag_end - 1)),
                                   attr_int(tag, "rowspan"), attr_int(tag, "colspan")});
            c = close + 5;
        }
        pos = end + 5;
    }
    return rows;
}

std::string md_cell(const std::string& text) {
    std::string out;
    for (const char ch : text) {
        if (ch == '|') {
            out += "\\|";
        } else if (ch == '\n' || ch == '\r') {
            out += ' ';
        } else {
            out += ch;
        }
    }
    return out;
}

// The cells on a plain grid: the text sits in the first position of a span, the other positions stay empty
std::vector<std::vector<std::string>> lay_out_grid(const std::vector<std::vector<MdCell>>& rows) {
    std::vector<std::vector<std::string>> grid(rows.size());
    std::vector<std::vector<bool>> taken(rows.size());
    for (size_t r = 0; r < rows.size(); ++r) {
        size_t c = 0;
        for (const MdCell& cell : rows[r]) {
            while (c < taken[r].size() && taken[r][c]) ++c;
            for (size_t dr = 0; dr < static_cast<size_t>(cell.rowspan) && r + dr < rows.size(); ++dr) {
                taken[r + dr].resize(std::max<size_t>(taken[r + dr].size(), c + cell.colspan), false);
                grid[r + dr].resize(taken[r + dr].size());
                for (size_t dc = 0; dc < static_cast<size_t>(cell.colspan); ++dc) taken[r + dr][c + dc] = true;
            }
            grid[r][c] = md_cell(cell.text);
            c += static_cast<size_t>(cell.colspan);
        }
    }
    return grid;
}

}  // namespace

std::string html_table_to_markdown(const std::string& html) {
    auto grid = lay_out_grid(parse_html_rows(html));
    if (grid.empty()) return "";
    size_t ncols = 0;
    for (const auto& row : grid) ncols = std::max(ncols, row.size());
    std::string out;
    for (size_t r = 0; r < grid.size(); ++r) {
        grid[r].resize(ncols);
        out += '|';
        for (const std::string& cell : grid[r]) out += ' ' + cell + " |";
        out += '\n';
        if (r == 0) {
            out += '|';
            for (size_t c = 0; c < ncols; ++c) out += " --- |";
            out += '\n';
        }
    }
    out.pop_back();
    return out;
}

}  // namespace tona::mineru
