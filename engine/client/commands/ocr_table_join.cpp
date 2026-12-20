// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/ocr_table_join.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <sstream>
#include <string_view>
#include <utility>

namespace tona::client {

namespace {

using nlohmann::json;

// Limits of one table, as in the Go reader: the answer of a local model is still untrusted input.
constexpr size_t kMaxRows = 512;
constexpr int kMaxCols = 64;

// A table cut by the page edge runs to the bottom margin and resumes at the top margin, so its first piece ends in the
// lower half of its page and its second starts in the upper half. Half the page separates these from a short table in
// the middle without a tight limit that a large bottom margin would miss.
constexpr double kPageHalf = 0.5;
// The pieces keep the column layout of one table, so their boxes span nearly the same width. The reader's boxes differ
// by a few percent between pages; 0.8 of the wider span tolerates that and rejects a narrower side table.
constexpr double kMinWidthOverlap = 0.8;

constexpr std::string_view kSkipBetweenTable[] = {"table_caption", "table_footnote", "image_caption", "image_footnote",
                                                  "header",        "footer",         "page_number",   "page_footnote"};

bool skipped_between_tables(const std::string& type) {
    return std::ranges::find(kSkipBetweenTable, type) != std::end(kSkipBetweenTable);
}

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string collapse(const std::string& s) {
    std::istringstream in(s);
    std::string word, out;
    while (in >> word) out += (out.empty() ? "" : " ") + word;
    return out;
}

// The decoded entity at `at` (appended to out) and its length, 0 when there is none
size_t take_entity(std::string_view s, size_t at, std::string& out) {
    static const std::pair<std::string_view, char> kEntities[] = {{"&amp;", '&'},  {"&lt;", '<'},   {"&gt;", '>'},
                                                                  {"&quot;", '"'}, {"&#39;", '\''}, {"&nbsp;", ' '}};
    for (const auto& [name, to] : kEntities)
        if (s.substr(at, name.size()) == name) return out.push_back(to), name.size();
    return 0;
}

struct Tag {
    std::string name;  // lower case
    bool closing = false;
    std::string attrs;  // lower case
    size_t end = 0;     // offset after the '>'
};

bool read_tag(std::string_view s, size_t at, Tag& tag) {
    const size_t gt = s.find('>', at);
    if (gt == std::string_view::npos) return false;
    std::string raw = lower(std::string(s.substr(at + 1, gt - at - 1)));
    tag = Tag{};
    tag.end = gt + 1;
    if (!raw.empty() && raw.front() == '/') tag.closing = true, raw.erase(0, 1);
    const size_t sp = raw.find_first_of(" \t\r\n");
    tag.name = raw.substr(0, sp);
    if (sp != std::string::npos) tag.attrs = raw.substr(sp + 1);
    while (!tag.name.empty() && tag.name.back() == '/') tag.name.pop_back();
    return true;
}

int int_attr(const std::string& attrs, const std::string& key, int fallback) {
    const size_t at = attrs.find(key + "=");
    if (at == std::string::npos) return fallback;
    size_t i = at + key.size() + 1;
    while (i < attrs.size() && (attrs[i] == '"' || attrs[i] == '\'' || attrs[i] == ' ')) ++i;
    int v = 0;
    bool any = false;
    for (; i < attrs.size() && std::isdigit(static_cast<unsigned char>(attrs[i])) && v < 100000; ++i)
        v = v * 10 + (attrs[i] - '0'), any = true;
    return any ? v : fallback;
}

// The state of the scan over the HTML of one table
struct Scan {
    HtmlTable table;
    std::vector<std::string> row;
    std::vector<int> row_cols;
    size_t row_start = 0;
    std::string text;
    bool in_cell = false;
    int col = 0;
    int colspan = 1;
    std::set<std::pair<size_t, int>> covered;  // grid positions taken by a rowspan of an earlier row

    void close_cell() {
        if (!in_cell) return;
        row.push_back(collapse(text));
        text.clear();
        in_cell = false;
    }
    void close_row() {
        close_cell();
        if (!row.empty() && table.rows.size() < kMaxRows) {
            table.rows.push_back(std::move(row));
            table.cols.push_back(std::move(row_cols));
            table.row_begin.push_back(row_start);
        }
        row.clear();
        row_cols.clear();
        col = 0;
    }
    void open_cell(const Tag& tag) {
        close_cell();
        text.clear();
        while (covered.contains({table.rows.size(), col})) ++col;
        const int rowspan = std::clamp(int_attr(tag.attrs, "rowspan", 1), 1, static_cast<int>(kMaxRows));
        colspan = std::clamp(int_attr(tag.attrs, "colspan", 1), 1, kMaxCols);
        if (col >= kMaxCols) return;
        for (int r = 1; r < rowspan; ++r)
            for (int k = 0; k < colspan; ++k) covered.insert({table.rows.size() + r, col + k});
        row_cols.push_back(col);
        col += colspan;
        table.num_cols = std::max(table.num_cols, std::min(col, kMaxCols));
        in_cell = true;
    }
};

// Reads the text or entity at `at` into the open cell (text outside a cell is dropped) and returns its length
size_t take_text(std::string_view html, size_t at, Scan& scan) {
    std::string sink;
    std::string& out = scan.in_cell ? scan.text : sink;
    if (html[at] == '&')
        if (const size_t used = take_entity(html, at, out); used > 0) return used;
    out.push_back(html[at]);
    return 1;
}

}  // namespace

HtmlTable parse_html_table(std::string_view html) {
    Scan scan;
    for (size_t pos = 0; pos < html.size();) {
        if (html[pos] != '<') {
            pos += take_text(html, pos, scan);
            continue;
        }
        Tag tag;
        if (!read_tag(html, pos, tag)) break;
        if (tag.name == "tr") {
            scan.close_row();
            scan.row_start = pos;
        } else if ((tag.name == "td" || tag.name == "th") && !tag.closing) {
            scan.open_cell(tag);
        } else if (tag.name == "td" || tag.name == "th") {
            scan.close_cell();
        } else if (tag.name == "br" && scan.in_cell) {
            scan.text.push_back(' ');
        }
        pos = tag.end;
    }
    scan.close_row();
    return std::move(scan.table);
}

namespace {

std::string string_at(const json& obj, const char* key) {
    const auto it = obj.find(key);
    return it != obj.end() && it->is_string() ? it->get<std::string>() : std::string();
}

struct Box {
    double x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};

Box box_of(const json& block) {
    Box b;
    const auto it = block.find("bbox");
    if (it == block.end() || !it->is_array() || it->size() != 4) return b;
    double v[4];
    for (size_t i = 0; i < 4; ++i) v[i] = (*it)[i].is_number() ? (*it)[i].get<double>() : 0.0;
    return Box{v[0], v[1], v[2], v[3]};
}

// A block counts when the reader transcribed it: Go drops blocks without content, and tables without a row.
bool counts(const json& b) {
    if (!b.is_object() || collapse(string_at(b, "content")).empty()) return false;
    return string_at(b, "type") != "table" || !parse_html_table(string_at(b, "content")).rows.empty();
}

// The index of the table the page ends (or starts) with, stepping over the types of the skip list; -1 when something
// else comes first. Source: mineru-vl-utils 2.1.0, post_process/cross_page_table.py, _find_last_table_index and
// _find_first_table_index.
int edge_table(const json& blocks, bool from_end) {
    const int n = static_cast<int>(blocks.size());
    for (int k = 0; k < n; ++k) {
        const int i = from_end ? n - 1 - k : k;
        if (!counts(blocks[i])) continue;
        const std::string type = string_at(blocks[i], "type");
        if (type == "table") return i;
        if (!skipped_between_tables(type)) return -1;
    }
    return -1;
}

bool tables_align(const Box& prev, const Box& cur) {
    if (prev.y1 < kPageHalf || cur.y0 > kPageHalf) return false;
    const double overlap = std::min(prev.x1, cur.x1) - std::max(prev.x0, cur.x0);
    const double narrow = std::min(prev.x1 - prev.x0, cur.x1 - cur.x0);
    const double wide = std::max(prev.x1 - prev.x0, cur.x1 - cur.x0);
    return narrow > 0 && overlap >= kMinWidthOverlap * wide;
}

bool same_row(const std::vector<std::string>& a, const std::vector<std::string>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (lower(a[i]) != lower(b[i])) return false;
    return true;
}

// The leading rows of `next` that repeat the leading rows of `prev`
size_t repeated_header_rows(const HtmlTable& prev, const HtmlTable& next) {
    size_t n = 0;
    while (n < prev.rows.size() && n < next.rows.size() && same_row(prev.rows[n], next.rows[n])) ++n;
    return n;
}

std::string pipe_row(const HtmlTable& t, size_t r) {
    std::vector<std::string> vals(static_cast<size_t>(t.num_cols));
    for (size_t c = 0; c < t.rows[r].size(); ++c) {
        std::string cell;
        for (const char ch : t.rows[r][c]) cell += ch == '|' ? std::string("\\|") : std::string(1, ch);
        if (const size_t at = static_cast<size_t>(t.cols[r][c]); at < vals.size()) vals[at] = cell;
    }
    std::string out = "|";
    for (const std::string& v : vals) out += " " + v + " |";
    return out;
}

std::string pipe_table(const HtmlTable& t) {
    std::string out;
    for (size_t r = 0; r < t.rows.size(); ++r) {
        out += (r ? "\n" : "") + pipe_row(t, r);
        if (r == 0) {
            out += "\n|";
            for (int c = 0; c < t.num_cols; ++c) out += " --- |";
        }
    }
    return out;
}

// The HTML of the joined table: the first table without its closing tag, the data rows of the second, one closing tag.
std::string joined_html(const std::string& first, const std::string& second, const HtmlTable& t2, size_t skip) {
    const size_t end1 = lower(first).rfind("</table>");
    const size_t end2 = lower(second).rfind("</table>");
    const size_t from = t2.row_begin[skip];
    const std::string tail =
        second.substr(from, end2 == std::string::npos || end2 < from ? std::string::npos : end2 - from);
    return first.substr(0, end1) + tail + "</table>";
}

}  // namespace

TableJoin join_continued_table(json& prev_blocks, json& cur_blocks) {
    TableJoin out;
    if (!prev_blocks.is_array() || !cur_blocks.is_array()) return out;
    const int pi = edge_table(prev_blocks, true);
    const int ci = edge_table(cur_blocks, false);
    if (pi < 0 || ci < 0) return out;
    const std::string html1 = string_at(prev_blocks[pi], "content");
    const std::string html2 = string_at(cur_blocks[ci], "content");
    const HtmlTable t1 = parse_html_table(html1);
    const HtmlTable t2 = parse_html_table(html2);
    if (t1.num_cols != t2.num_cols || !tables_align(box_of(prev_blocks[pi]), box_of(cur_blocks[ci]))) return out;
    const size_t skip = repeated_header_rows(t1, t2);
    if (skip >= t2.rows.size() || t2.rows[skip].size() != t1.rows.back().size()) return out;

    HtmlTable all = t1;
    for (size_t r = skip; r < t2.rows.size(); ++r) {
        all.rows.push_back(t2.rows[r]);
        all.cols.push_back(t2.cols[r]);
    }
    prev_blocks[pi]["content"] = joined_html(html1, html2, t2, skip);
    const Box a = box_of(prev_blocks[pi]);
    const Box b = box_of(cur_blocks[ci]);
    prev_blocks[pi]["bbox"] = {std::min(a.x0, b.x0), std::min(a.y0, b.y0), std::max(a.x1, b.x1), std::max(a.y1, b.y1)};
    cur_blocks.erase(cur_blocks.begin() + ci);
    out.joined = true;
    out.joined_pipe_table = pipe_table(all);
    return out;
}

namespace {

// The first and the last pipe table of a Markdown text as [begin, end) of the lines that start with '|'
std::pair<size_t, size_t> pipe_run(const std::string& md, bool last) {
    std::pair<size_t, size_t> best{std::string::npos, std::string::npos};
    for (size_t at = 0; at < md.size();) {
        size_t begin = at;
        while (at < md.size() && md[at] == '|') {
            const size_t nl = md.find('\n', at);
            at = nl == std::string::npos ? md.size() : nl + 1;
        }
        if (at > begin) {
            if (best.first == std::string::npos || last) best = {begin, at};
            if (!last) return best;
            continue;
        }
        const size_t nl = md.find('\n', at);
        at = nl == std::string::npos ? md.size() : nl + 1;
    }
    return best;
}

}  // namespace

void join_markdown_tables(std::string& prev_markdown, std::string& cur_markdown, const std::string& joined_pipe_table) {
    const auto [pb, pe] = pipe_run(prev_markdown, true);
    const auto [cb, ce] = pipe_run(cur_markdown, false);
    if (pb == std::string::npos || cb == std::string::npos) return;
    const bool tail_newline = pe > pb && prev_markdown[pe - 1] == '\n';
    prev_markdown.replace(pb, pe - pb, joined_pipe_table + (tail_newline ? "\n" : ""));
    size_t end = ce;
    while (end < cur_markdown.size() && cur_markdown[end] == '\n') ++end;
    cur_markdown.erase(cb, end - cb);
}

}  // namespace tona::client
