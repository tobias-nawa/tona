// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/ocr_markdown.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <vector>

namespace tona::client {

namespace {

using nlohmann::json;

std::string html_unescape(const std::string& s) {
    static const std::pair<std::string_view, char> kEntities[] = {{"&lt;", '<'},    {"&gt;", '>'},   {"&quot;", '"'},
                                                                  {"&#x27;", '\''}, {"&#39;", '\''}, {"&amp;", '&'}};
    std::string out;
    for (size_t i = 0; i < s.size();) {
        bool hit = false;
        if (s[i] == '&') {
            for (const auto& [name, ch] : kEntities) {
                if (s.compare(i, name.size(), name) != 0) continue;
                out += ch;
                i += name.size();
                hit = true;
                break;
            }
        }
        if (!hit) out += s[i++];
    }
    return out;
}

struct Cell {
    std::string text;
    int rowspan = 1;
    int colspan = 1;
};

int attr_int(const std::string& tag, const std::string& name) {
    const size_t p = tag.find(name + "=\"");
    if (p == std::string::npos) return 1;
    return static_cast<int>(std::max(1L, std::strtol(tag.c_str() + p + name.size() + 2, nullptr, 10)));
}

// The rows of the HTML the server writes: <tr> rows of <td> cells with rowspan and colspan
std::vector<std::vector<Cell>> parse_rows(const std::string& html) {
    std::vector<std::vector<Cell>> rows;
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

std::string pipe_safe(const std::string& text) {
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
std::vector<std::vector<std::string>> lay_out_grid(const std::vector<std::vector<Cell>>& rows) {
    std::vector<std::vector<std::string>> grid(rows.size());
    std::vector<std::vector<bool>> taken(rows.size());
    for (size_t r = 0; r < rows.size(); ++r) {
        size_t c = 0;
        for (const Cell& cell : rows[r]) {
            while (c < taken[r].size() && taken[r][c]) ++c;
            for (size_t dr = 0; dr < static_cast<size_t>(cell.rowspan) && r + dr < rows.size(); ++dr) {
                taken[r + dr].resize(std::max<size_t>(taken[r + dr].size(), c + cell.colspan), false);
                grid[r + dr].resize(taken[r + dr].size());
                for (size_t dc = 0; dc < static_cast<size_t>(cell.colspan); ++dc) taken[r + dr][c + dc] = true;
            }
            grid[r][c] = pipe_safe(cell.text);
            c += static_cast<size_t>(cell.colspan);
        }
    }
    return grid;
}

std::string table_to_markdown(const std::string& html) {
    auto grid = lay_out_grid(parse_rows(html));
    if (grid.empty()) return "";
    size_t ncols = 0;
    for (const auto& row : grid) ncols = std::max(ncols, row.size());
    std::string out;
    for (size_t r = 0; r < grid.size(); ++r) {
        grid[r].resize(ncols);
        out += '|';
        for (const std::string& cell : grid[r]) out += ' ' + cell + " |";
        out += '\n';
        if (r != 0) continue;
        out += '|';
        for (size_t c = 0; c < ncols; ++c) out += " --- |";
        out += '\n';
    }
    out.pop_back();
    return out;
}

// A CJK ideograph (CJK Unified Ideographs or Extension A) in the three-byte UTF-8 range
bool has_cjk(const std::string& s) {
    for (size_t i = 0; i + 2 < s.size();) {
        const auto c = static_cast<unsigned char>(s[i]);
        if (c < 0xE0 || c >= 0xF0) {
            ++i;
            continue;
        }
        const unsigned cp = (c & 0x0Fu) << 12 | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6 |
                            (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
        if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF)) return true;
        i += 3;
    }
    return false;
}

std::string string_at(const json& obj, const char* key) {
    const auto it = obj.find(key);
    return it != obj.end() && it->is_string() ? it->get<std::string>() : std::string();
}

}  // namespace

std::string blocks_to_markdown(const json& blocks) {
    std::vector<std::string> parts;
    long last_text = -1;
    if (!blocks.is_array()) return "";
    for (const json& b : blocks) {
        if (!b.is_object()) continue;
        const std::string type = string_at(b, "type");
        const std::string raw = string_at(b, "content");
        if (raw.empty()) continue;
        std::string content = type == "table" ? table_to_markdown(raw) : raw;
        if (content.empty()) continue;
        const auto merge = b.find("merge_prev");
        if (merge != b.end() && merge->is_boolean() && merge->get<bool>() && last_text >= 0) {
            parts[static_cast<size_t>(last_text)] += (has_cjk(content) ? "" : " ") + content;
            continue;
        }
        parts.push_back(std::move(content));
        if (type == "text") last_text = static_cast<long>(parts.size()) - 1;
    }
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) out += (i ? "\n\n" : "") + parts[i];
    return out;
}

}  // namespace tona::client
