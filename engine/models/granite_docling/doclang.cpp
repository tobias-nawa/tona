// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/granite_docling/doclang.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace tona::doclang {

namespace {

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

std::string trim_ws(std::string_view sv) {
    size_t a = 0;
    size_t b = sv.size();
    while (a < b && is_space(sv[a])) ++a;
    while (b > a && is_space(sv[b - 1])) --b;
    return std::string(sv.substr(a, b - a));
}

bool parse_int(std::string_view sv, int& out) {
    if (sv.empty()) return false;
    size_t i = 0;
    bool neg = false;
    if (sv[0] == '-' || sv[0] == '+') {
        neg = (sv[0] == '-');
        i = 1;
    }
    if (i >= sv.size()) return false;
    int64_t val = 0;
    for (; i < sv.size(); ++i) {
        if (sv[i] < '0' || sv[i] > '9') return false;
        val = val * 10 + (sv[i] - '0');
        if (val > static_cast<int64_t>(std::numeric_limits<int>::max()) + 1) return false;
    }
    const int64_t signed_val = neg ? -val : val;
    if (signed_val < std::numeric_limits<int>::min() || signed_val > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(signed_val);
    return true;
}

std::string decode_entities(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0; i < sv.size(); ++i) {
        if (sv[i] != '&') {
            out.push_back(sv[i]);
            continue;
        }
        const size_t semi = sv.find(';', i + 1);
        if (semi == std::string_view::npos || semi - i > 10) {
            out.push_back('&');
            continue;
        }
        const std::string_view ent = sv.substr(i + 1, semi - i - 1);
        if (ent == "amp") {
            out.push_back('&');
        } else if (ent == "lt") {
            out.push_back('<');
        } else if (ent == "gt") {
            out.push_back('>');
        } else if (ent == "quot") {
            out.push_back('"');
        } else if (ent == "apos") {
            out.push_back('\'');
        } else {
            out.append(sv.substr(i, semi - i + 1));
        }
        i = semi;
    }
    return out;
}

void skip_spaces(std::string_view sv, size_t& pos) {
    while (pos < sv.size() && is_space(sv[pos])) ++pos;
}

std::string_view read_attr_token(std::string_view attrs, size_t& pos) {
    const char q = attrs[pos];
    if (q == '"' || q == '\'') {
        ++pos;
        const size_t vstart = pos;
        const size_t vend = attrs.find(q, pos);
        if (vend == std::string_view::npos) {
            pos = attrs.size();
            return {};
        }
        pos = vend + 1;
        return attrs.substr(vstart, vend - vstart);
    }
    const size_t vstart = pos;
    while (pos < attrs.size() && !is_space(attrs[pos])) ++pos;
    return attrs.substr(vstart, pos - vstart);
}

std::string_view attr_value(std::string_view attrs, std::string_view key) {
    size_t pos = 0;
    while (pos < attrs.size()) {
        skip_spaces(attrs, pos);
        const size_t kstart = pos;
        while (pos < attrs.size() && attrs[pos] != '=' && !is_space(attrs[pos])) ++pos;
        const std::string_view name = attrs.substr(kstart, pos - kstart);
        skip_spaces(attrs, pos);
        if (pos >= attrs.size() || attrs[pos] != '=') continue;
        ++pos;
        skip_spaces(attrs, pos);
        if (pos >= attrs.size()) break;
        const std::string_view val = read_attr_token(attrs, pos);
        if (name == key) return val;
    }
    return {};
}

struct TagInfo {
    bool is_close = false;
    bool self_closing = false;
    std::string_view name;
    std::string_view attrs;
};

TagInfo parse_tag_inner(std::string_view raw) {
    TagInfo t{};
    size_t a = 0;
    size_t b = raw.size();
    while (a < b && is_space(raw[a])) ++a;
    while (b > a && is_space(raw[b - 1])) --b;
    if (a < b && raw[a] == '/') {
        t.is_close = true;
        ++a;
    }
    if (!t.is_close && b > a && raw[b - 1] == '/') {
        t.self_closing = true;
        --b;
    }
    size_t nend = a;
    while (nend < b && !is_space(raw[nend])) ++nend;
    t.name = raw.substr(a, nend - a);
    if (nend < b) t.attrs = raw.substr(nend, b - nend);
    return t;
}

bool try_parse_location(const TagInfo& tag, int& coord) {
    if (tag.is_close) return false;
    if (tag.name == "location") return parse_int(attr_value(tag.attrs, "value"), coord);
    if (tag.name.starts_with("loc_")) return parse_int(tag.name.substr(4), coord);
    return false;
}

bool in_list(std::string_view name, std::initializer_list<std::string_view> items) {
    for (std::string_view s : items) {
        if (s == name) return true;
    }
    return false;
}

bool is_otsl_tag(std::string_view name) {
    return in_list(name, {"fcel", "ched", "rhed", "srow", "ecel", "lcel", "ucel", "xcel", "nl"});
}

struct BlockSpec {
    std::string type;
    int level = 0;
    bool is_table = false;
};

bool classify_block_tag(const TagInfo& tag, BlockSpec& out) {
    if (in_list(tag.name, {"text", "paragraph"})) {
        out = {"paragraph", 0, false};
        return true;
    }
    if (tag.name == "heading" || tag.name.starts_with("section_header_level_")) {
        int lvl = 1;
        const std::string_view raw = tag.name == "heading" ? attr_value(tag.attrs, "level") : tag.name.substr(21);
        parse_int(raw, lvl);
        out = {"heading", std::clamp(lvl, 1, 6), false};
        return true;
    }
    if (in_list(tag.name, {"list_text", "list_item"})) {
        out = {"list_item", 0, false};
        return true;
    }
    if (in_list(tag.name, {"table", "otsl", "tabular"})) {
        out = {"table", 0, true};
        return true;
    }
    if (in_list(tag.name, {"form_text", "field_item", "key_value"})) {
        out = {"form_field", 0, false};
        return true;
    }
    if (in_list(tag.name, {"title", "formula", "code", "picture", "caption", "description", "footnote", "page_header",
                           "page_footer", "handwriting"})) {
        out = {std::string(tag.name), 0, false};
        return true;
    }
    return false;
}

// Hard caps for OTSL tables to prevent quadratic memory growth from malformed or adversarial model output.
constexpr int kMaxTableRows = 4096;
constexpr int kMaxTableCols = 256;
constexpr size_t kMaxTableCells = 65536;

class OtslBuilder {
public:
    void feed_tag(std::string_view name) {
        if (name == "nl") {
            active_cell_ = -1;
            if (col_ > 0 && row_ < kMaxTableRows) {
                ++row_;
                col_ = 0;
            }
            return;
        }
        const size_t next_rows = std::max(grid_.size(), static_cast<size_t>(row_) + 1);
        const size_t next_cols = std::max(max_cols_, static_cast<size_t>(col_) + 1);
        if (!within_limits(next_rows, next_cols)) {
            active_cell_ = -1;
            truncated_ = true;
            return;
        }
        while (grid_.size() <= static_cast<size_t>(row_)) grid_.emplace_back();
        max_cols_ = next_cols;
        if (name == "lcel")
            merge_anchor(cell_at(row_, col_ - 1), false, true);
        else if (name == "ucel")
            merge_anchor(cell_at(row_ - 1, col_), true, false);
        else if (name == "xcel")
            merge_both();
        else
            start_cell(name);
    }

    void feed_text(std::string_view text) {
        if (active_cell_ < 0 || active_cell_ >= static_cast<int>(cells_.size())) return;
        cells_[static_cast<size_t>(active_cell_)].text += decode_entities(text);
    }

    void finalize(DocBlock& block, bool& page_truncated) {
        if (truncated_) page_truncated = true;
        const size_t num_rows = std::min(grid_.size(), static_cast<size_t>(kMaxTableRows));
        size_t max_cols = 0;
        for (size_t r = 0; r < num_rows; ++r) max_cols = std::max(max_cols, grid_[r].size());
        max_cols = std::min(max_cols, static_cast<size_t>(kMaxTableCols));
        const size_t safe_rows =
            (max_cols > 0 && num_rows > kMaxTableCells / max_cols) ? kMaxTableCells / max_cols : num_rows;
        for (DocTableCell& c : cells_) c.text = trim_ws(c.text);
        block.rows.assign(safe_rows, std::vector<std::string>(max_cols));
        for (const DocTableCell& c : cells_) {
            if (c.row >= 0 && static_cast<size_t>(c.row) < block.rows.size() && c.col >= 0 &&
                static_cast<size_t>(c.col) < max_cols)
                block.rows[static_cast<size_t>(c.row)][static_cast<size_t>(c.col)] = c.text;
        }
        block.cells = std::move(cells_);
        std::string flat;
        for (size_t r = 0; r < block.rows.size(); ++r) {
            if (r > 0) flat.push_back('\n');
            for (size_t c = 0; c < block.rows[r].size(); ++c) {
                if (c > 0) flat += " | ";
                flat += block.rows[r][c];
            }
        }
        block.text = std::move(flat);
    }

private:
    bool within_limits(size_t next_rows, size_t next_cols) const {
        return row_ < kMaxTableRows && col_ < kMaxTableCols && cells_.size() < kMaxTableCells &&
               next_rows <= static_cast<size_t>(kMaxTableRows) && next_cols <= static_cast<size_t>(kMaxTableCols) &&
               next_rows * next_cols <= kMaxTableCells;
    }

    int cell_at(int r, int c) const {
        if (r < 0 || c < 0 || static_cast<size_t>(r) >= grid_.size()) return -1;
        const auto& row = grid_[static_cast<size_t>(r)];
        return static_cast<size_t>(c) < row.size() ? row[static_cast<size_t>(c)] : -1;
    }

    void start_cell(std::string_view name) {
        DocTableCell cell{};
        cell.row = row_;
        cell.col = col_;
        cell.is_header = (name == "ched" || name == "rhed");
        cell.is_row_header = (name == "rhed");
        cell.is_section_row = (name == "srow");
        const int idx = static_cast<int>(cells_.size());
        cells_.push_back(std::move(cell));
        grid_[static_cast<size_t>(row_)].push_back(idx);
        active_cell_ = (name == "ecel") ? -1 : idx;
        ++col_;
    }

    void merge_anchor(int anchor, bool span_row, bool span_col) {
        grid_[static_cast<size_t>(row_)].push_back(anchor);
        if (anchor >= 0) {
            DocTableCell& c = cells_[static_cast<size_t>(anchor)];
            if (span_row) c.row_span = std::max(c.row_span, row_ - c.row + 1);
            if (span_col) c.col_span = std::max(c.col_span, col_ - c.col + 1);
        }
        active_cell_ = -1;
        ++col_;
    }

    void merge_both() {
        int anchor = cell_at(row_ - 1, col_ - 1);
        if (anchor < 0) anchor = cell_at(row_, col_ - 1);
        if (anchor < 0) anchor = cell_at(row_ - 1, col_);
        merge_anchor(anchor, true, true);
    }

    int row_ = 0;
    int col_ = 0;
    int active_cell_ = -1;
    size_t max_cols_ = 0;
    bool truncated_ = false;
    std::vector<DocTableCell> cells_;
    std::vector<std::vector<int>> grid_;
};

struct ActiveBlock {
    std::string open_tag;
    DocBlock block;
    std::vector<int> coords;
    bool is_table = false;
    OtslBuilder otsl;
};

void assign_bbox(ActiveBlock& ab, float grid_size) {
    if (ab.coords.size() < 4) return;
    const float inv = grid_size > 0.0f ? 1.0f / grid_size : 1.0f / 512.0f;
    float x0 = std::clamp(static_cast<float>(ab.coords[0]) * inv, 0.0f, 1.0f);
    float y0 = std::clamp(static_cast<float>(ab.coords[1]) * inv, 0.0f, 1.0f);
    float x1 = std::clamp(static_cast<float>(ab.coords[2]) * inv, 0.0f, 1.0f);
    float y1 = std::clamp(static_cast<float>(ab.coords[3]) * inv, 0.0f, 1.0f);
    if (x1 < x0) std::swap(x0, x1);
    if (y1 < y0) std::swap(y0, y1);
    ab.block.bbox = {x0, y0, x1, y1, true};
}

void flush_active(ActiveBlock& ab, DocPage& page, float grid_size) {
    assign_bbox(ab, grid_size);
    if (ab.is_table) {
        ab.otsl.finalize(ab.block, page.truncated);
    } else {
        ab.block.text = trim_ws(ab.block.text);
    }
    const bool has_content = !ab.block.text.empty() || !ab.block.rows.empty() || ab.block.bbox.valid;
    if (has_content) page.blocks.push_back(std::move(ab.block));
}

void handle_inline_tag(const TagInfo& tag, ActiveBlock& cur) {
    if (tag.name == "br") {
        cur.block.text.push_back('\n');
    } else if (tag.name == "handwriting") {
        cur.block.has_handwriting = true;
    } else if (tag.name == "checkbox") {
        const std::string_view sel = attr_value(tag.attrs, "selected");
        const std::string_view cls = attr_value(tag.attrs, "class");
        const bool checked = (sel == "true" || cls == "selected");
        cur.block.text += checked ? "[x] " : "[ ] ";
    }
}

void feed_otsl_open(std::string_view name, std::vector<ActiveBlock>& stack) {
    if (stack.empty() || !stack.back().is_table) {
        ActiveBlock tb{};
        tb.open_tag = "otsl";
        tb.block.type = "table";
        tb.is_table = true;
        stack.push_back(std::move(tb));
    }
    stack.back().otsl.feed_tag(name);
}

bool try_handle_nested_inline(const TagInfo& tag, std::vector<ActiveBlock>& stack) {
    if (stack.empty()) return false;
    if (tag.name == "handwriting") {
        stack.back().block.has_handwriting = true;
        return true;
    }
    if (stack.back().is_table && in_list(tag.name, {"otsl", "tabular"})) return true;
    if (in_list(tag.name, {"br", "checkbox"})) {
        handle_inline_tag(tag, stack.back());
        return true;
    }
    return false;
}

void handle_open_tag(const TagInfo& tag, std::vector<ActiveBlock>& stack, DocPage& page, float grid_size) {
    int coord = 0;
    if (try_parse_location(tag, coord)) {
        if (!stack.empty() && stack.back().coords.size() < 4) stack.back().coords.push_back(coord);
        return;
    }
    if (is_otsl_tag(tag.name)) {
        feed_otsl_open(tag.name, stack);
        return;
    }
    if (try_handle_nested_inline(tag, stack)) return;
    BlockSpec spec{};
    if (!classify_block_tag(tag, spec)) return;
    const bool valid_nest = !stack.empty() &&
                            in_list(stack.back().block.type, {"table", "picture", "code", "formula"}) &&
                            in_list(spec.type, {"caption", "description"});
    if (!stack.empty() && !valid_nest) {
        // Recover from missing close tag on the previous sibling block.
        page.truncated = true;
        flush_active(stack.back(), page, grid_size);
        stack.pop_back();
    }
    ActiveBlock ab{};
    ab.open_tag = std::string(tag.name);
    ab.block.type = std::move(spec.type);
    ab.block.level = spec.level;
    ab.block.has_handwriting = (ab.block.type == "handwriting");
    ab.is_table = spec.is_table;
    stack.push_back(std::move(ab));
}

void handle_close_tag(std::string_view name, std::vector<ActiveBlock>& stack, DocPage& page, float grid_size) {
    if (stack.empty()) return;
    if (stack.back().open_tag == name) {
        flush_active(stack.back(), page, grid_size);
        stack.pop_back();
        return;
    }
    // Check if an outer block on the stack matches (e.g. unclosed inner <caption> inside <table>).
    for (size_t i = stack.size(); i > 0; --i) {
        if (stack[i - 1].open_tag == name) {
            page.truncated = true;
            while (stack.size() >= i) {
                flush_active(stack.back(), page, grid_size);
                stack.pop_back();
            }
            return;
        }
    }
}

void feed_text_chunk(std::string_view chunk, std::vector<ActiveBlock>& stack) {
    if (chunk.empty() || stack.empty()) return;
    if (stack.back().is_table)
        stack.back().otsl.feed_text(chunk);
    else
        stack.back().block.text += decode_entities(chunk);
}

}  // namespace

DocPage parse_doclang(std::string_view xml, float grid_size) {
    DocPage page{};
    std::vector<ActiveBlock> stack;
    bool saw_doclang_open = false;
    bool saw_doclang_close = false;
    size_t pos = 0;
    while (pos < xml.size()) {
        const size_t lt = xml.find('<', pos);
        if (lt == std::string_view::npos) {
            feed_text_chunk(xml.substr(pos), stack);
            break;
        }
        feed_text_chunk(xml.substr(pos, lt - pos), stack);
        const size_t gt = xml.find('>', lt + 1);
        if (gt == std::string_view::npos) {
            page.truncated = true;
            break;
        }
        const TagInfo tag = parse_tag_inner(xml.substr(lt + 1, gt - lt - 1));
        pos = gt + 1;
        if (tag.name.empty()) continue;
        if (in_list(tag.name, {"doclang", "doctag"})) {
            if (tag.is_close)
                saw_doclang_close = true;
            else if (!tag.self_closing)
                saw_doclang_open = true;
            continue;
        }
        if (tag.is_close)
            handle_close_tag(tag.name, stack, page, grid_size);
        else
            handle_open_tag(tag, stack, page, grid_size);
    }
    if (!stack.empty()) {
        page.truncated = true;
        while (!stack.empty()) {
            flush_active(stack.back(), page, grid_size);
            stack.pop_back();
        }
    }
    if (saw_doclang_open && !saw_doclang_close) page.truncated = true;
    return page;
}

}  // namespace tona::doclang
