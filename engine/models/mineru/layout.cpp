// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Port of the layout parsing of mineru-vl-utils (OpenDataLab, Apache-2.0).
#include "models/mineru/layout.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <string_view>

namespace tona::mineru {

namespace {

// BLOCK_TYPES of mineru-vl-utils structs.py
const std::set<std::string>& block_types() {
    static const std::set<std::string> kTypes = {
        "text",           "title",          "doc_title",    "paragraph_title", "table",
        "equation",       "formula_number", "code",         "algorithm",       "aside_text",
        "ref_text",       "index",          "phonetic",     "list_item",       "caption",
        "table_caption",  "image_caption",  "code_caption", "footnote",        "table_footnote",
        "image_footnote", "header",         "footer",       "page_number",     "page_footnote",
        "image",          "chart",          "list",         "image_block",     "equation_block",
        "unknown"};
    return kTypes;
}

constexpr double kDedupIou = 0.9;  // LAYOUT_DEDUPLICATION_IOU_THRESHOLD
constexpr std::string_view kBoxStart = "<|box_start|>";
constexpr std::string_view kBoxEnd = "<|box_end|>";
constexpr std::string_view kRefStart = "<|ref_start|>";
constexpr std::string_view kRefEnd = "<|ref_end|>";
constexpr std::string_view kContd = "txt_contd_tgt";

struct RotateToken {
    std::string_view token;
    int angle;
};
constexpr RotateToken kRotateTokens[] = {
    {"<|rotate_up|>", 0}, {"<|rotate_right|>", 90}, {"<|rotate_down|>", 180}, {"<|rotate_left|>", 270}};

bool starts_with_at(std::string_view s, size_t pos, std::string_view prefix) {
    return s.size() >= pos + prefix.size() && s.compare(pos, prefix.size(), prefix) == 0;
}

bool is_space(char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }
bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_word(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

size_t skip_spaces(std::string_view s, size_t pos) {
    while (pos < s.size() && is_space(s[pos])) ++pos;
    return pos;
}

// Reads \d+ at pos; returns false when there is none. Values past 1000 only need to stay out of range.
bool read_int(std::string_view s, size_t& pos, long& out) {
    if (pos >= s.size() || !is_digit(s[pos])) return false;
    out = 0;
    while (pos < s.size() && is_digit(s[pos])) {
        out = std::min(out * 10 + (s[pos] - '0'), 1'000'000L);
        ++pos;
    }
    return true;
}

struct Box {
    long v[4];
    std::string type;
    int angle = kAngleNone;
    bool merge_prev = false;
};

// One match of the layout expression of mineru-vl-utils at `at` (which points at "<|box_start|>"); `end` is where the
// next match may begin (the next box start, or the end of the answer).
bool match_box(std::string_view s, size_t at, Box& box, size_t& end) {
    size_t pos = at + kBoxStart.size();
    for (int i = 0; i < 4; ++i) {
        if (i > 0) {
            const size_t sp = skip_spaces(s, pos);
            if (sp == pos) return false;  // \s+ needs at least one blank
            pos = sp;
        }
        if (!read_int(s, pos, box.v[i])) return false;
    }
    if (!starts_with_at(s, pos, kBoxEnd)) return false;
    pos += kBoxEnd.size();
    if (!starts_with_at(s, pos, kRefStart)) return false;
    pos += kRefStart.size();
    const size_t name_begin = pos;
    while (pos < s.size() && is_word(s[pos])) ++pos;
    if (pos == name_begin || !starts_with_at(s, pos, kRefEnd)) return false;
    box.type = std::string(s.substr(name_begin, pos - name_begin));
    std::transform(box.type.begin(), box.type.end(), box.type.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    pos += kRefEnd.size();
    for (const RotateToken& r : kRotateTokens) {
        if (starts_with_at(s, pos, r.token)) {
            box.angle = r.angle;
            pos += r.token.size();
            break;
        }
    }
    const size_t next = s.find(kBoxStart, pos);
    end = next == std::string_view::npos ? s.size() : next;
    box.merge_prev = s.substr(pos, end - pos).contains(kContd);
    return true;
}

// _convert_bbox: false when a coordinate is outside 0..1000 or the box is empty
bool convert_bbox(const long* v, double* out) {
    for (int i = 0; i < 4; ++i) {
        if (v[i] < 0 || v[i] > 1000) return false;
    }
    long x1 = v[0], y1 = v[1], x2 = v[2], y2 = v[3];
    if (x2 < x1) std::swap(x1, x2);
    if (y2 < y1) std::swap(y1, y2);
    if (x1 == x2 || y1 == y2) return false;
    out[0] = x1 / 1000.0;
    out[1] = y1 / 1000.0;
    out[2] = x2 / 1000.0;
    out[3] = y2 / 1000.0;
    return true;
}

double area(const double* b) { return std::max(0.0, b[2] - b[0]) * std::max(0.0, b[3] - b[1]); }

double intersection_area(const double* a, const double* b) {
    const double x1 = std::max(a[0], b[0]), y1 = std::max(a[1], b[1]);
    const double x2 = std::min(a[2], b[2]), y2 = std::min(a[3], b[3]);
    if (x2 <= x1 || y2 <= y1) return 0.0;
    return (x2 - x1) * (y2 - y1);
}

std::vector<Block> deduplicate(std::vector<Block> blocks) {
    std::vector<Block> kept;
    std::map<std::pair<std::string, int>, std::vector<size_t>> groups;  // indices into `kept`
    for (Block& block : blocks) {
        auto& group = groups[{block.type, block.angle}];
        const double a = area(block.bbox);
        bool duplicate = false;
        for (const size_t k : group) {
            const double inter = intersection_area(block.bbox, kept[k].bbox);
            const double uni = a + area(kept[k].bbox) - inter;
            if (uni > 0 && inter / uni > kDedupIou) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;
        group.push_back(kept.size());
        kept.push_back(std::move(block));
    }
    return kept;
}

}  // namespace

bool is_block_type(const std::string& name) { return block_types().contains(name); }

double cover_ratio(const double* inner, const double* outer) {
    const double a = area(inner);
    return a == 0.0 ? 0.0 : intersection_area(inner, outer) / a;
}

std::set<size_t> covered_indices(const std::vector<Block>& blocks, const std::set<std::string>& candidate_types,
                                 const std::set<std::string>& container_types, double threshold) {
    std::vector<size_t> containers;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (container_types.contains(blocks[i].type)) containers.push_back(i);
    }
    std::set<size_t> covered;
    if (containers.empty()) return covered;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (!candidate_types.contains(blocks[i].type)) continue;
        for (const size_t c : containers) {
            if (c != i && cover_ratio(blocks[i].bbox, blocks[c].bbox) >= threshold) {
                covered.insert(i);
                break;
            }
        }
    }
    return covered;
}

std::vector<Block> parse_layout(const std::string& answer) {
    std::vector<Block> blocks;
    const std::string_view s = answer;
    size_t at = s.find(kBoxStart);
    while (at != std::string_view::npos) {
        Box box{};
        size_t end = 0;
        if (!match_box(s, at, box, end)) {
            at = s.find(kBoxStart, at + 1);
            continue;
        }
        at = end < s.size() ? end : std::string_view::npos;
        Block b;
        if (!convert_bbox(box.v, b.bbox)) continue;
        if (box.type == "unknown") box.type = "image";
        if (box.type == "inline_formula" || !is_block_type(box.type)) continue;
        b.type = box.type;
        b.angle = box.angle;
        b.merge_prev = b.type == "text" && box.merge_prev;
        blocks.push_back(std::move(b));
    }
    blocks = deduplicate(std::move(blocks));
    const std::set<size_t> inside_table = covered_indices(blocks, {"text", "equation", "equation_block"}, {"table"});
    if (inside_table.empty()) return blocks;
    std::vector<Block> out;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (!inside_table.contains(i)) out.push_back(std::move(blocks[i]));
    }
    return out;
}

}  // namespace tona::mineru
