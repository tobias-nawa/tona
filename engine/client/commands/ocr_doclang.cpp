// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/ocr_doclang.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <filesystem>
#include <vector>

namespace tona::client {

namespace {

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

std::string trim_sv(std::string_view sv) {
    size_t a = 0, b = sv.size();
    while (a < b && is_ws(sv[a])) ++a;
    while (b > a && is_ws(sv[b - 1])) --b;
    return std::string(sv.substr(a, b - a));
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    for (size_t i = 0; i < sv.size(); ++i) out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i])));
    return out;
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
        if (ent == "amp")
            out.push_back('&');
        else if (ent == "lt")
            out.push_back('<');
        else if (ent == "gt")
            out.push_back('>');
        else if (ent == "quot")
            out.push_back('"');
        else if (ent == "apos")
            out.push_back('\'');
        else
            out.append(sv.substr(i, semi - i + 1));
        i = semi;
    }
    return out;
}

struct XmlTag {
    std::string name;
    std::string_view attrs;
    bool closing = false;
    bool self_close = false;
    size_t end_pos = 0;
};

bool read_tag(std::string_view s, size_t pos, XmlTag& out) {
    if (pos >= s.size() || s[pos] != '<') return false;
    const size_t gt = s.find('>', pos + 1);
    if (gt == std::string_view::npos) return false;
    out = XmlTag{};
    out.end_pos = gt + 1;
    std::string_view raw = s.substr(pos + 1, gt - pos - 1);
    while (!raw.empty() && is_ws(raw.front())) raw.remove_prefix(1);
    while (!raw.empty() && is_ws(raw.back())) raw.remove_suffix(1);
    if (raw.empty() || raw.front() == '?' || raw.front() == '!') return true;
    if (raw.front() == '/') {
        out.closing = true;
        raw.remove_prefix(1);
    } else if (raw.back() == '/') {
        out.self_close = true;
        raw.remove_suffix(1);
    }
    const size_t sp = raw.find_first_of(" \t\r\n");
    if (sp != std::string_view::npos) {
        out.name = to_lower_ascii(raw.substr(0, sp));
        out.attrs = raw.substr(sp + 1);
    } else {
        out.name = to_lower_ascii(raw);
    }
    return true;
}

std::string_view unwrap_root(std::string_view s) {
    for (const std::string_view root : {"doclang", "doctag"}) {
        const std::string open = "<" + std::string(root);
        const size_t idx = s.find(open);
        if (idx == std::string_view::npos) continue;
        const size_t gt = s.find('>', idx);
        if (gt == std::string_view::npos) continue;
        const size_t start = gt + 1;
        const std::string close = "</" + std::string(root) + ">";
        const size_t end = s.rfind(close);
        if (end == std::string_view::npos || end < start) return s.substr(start);
        return s.substr(start, end - start);
    }
    return s;
}

// Strip inline XML/coordinate tags (<loc_N>, <location .../>, etc.) and decode entities, preserving line breaks.
std::string clean_inline(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t pos = 0;
    while (pos < s.size()) {
        const size_t lt = s.find('<', pos);
        if (lt == std::string_view::npos) {
            out.append(s.substr(pos));
            break;
        }
        out.append(s.substr(pos, lt - pos));
        XmlTag tag;
        if (!read_tag(s, lt, tag)) {
            out.append(s.substr(lt));
            break;
        }
        if (tag.name == "br") out.push_back('\n');
        pos = tag.end_pos;
    }
    return trim_sv(decode_entities(out));
}

bool is_otsl_tag(std::string_view name) {
    return name == "fcel" || name == "ecel" || name == "ched" || name == "rhed" || name == "srow" || name == "lcel" ||
           name == "ucel" || name == "xcel" || name == "nl";
}

std::string read_otsl_cell_text(std::string_view s, size_t& pos) {
    std::string raw;
    while (pos < s.size()) {
        const size_t lt = s.find('<', pos);
        if (lt == std::string_view::npos) {
            raw.append(s.substr(pos));
            pos = s.size();
            break;
        }
        raw.append(s.substr(pos, lt - pos));
        XmlTag tag;
        if (!read_tag(s, lt, tag)) {
            pos = s.size();
            break;
        }
        if (is_otsl_tag(tag.name) || (tag.closing && (tag.name == "otsl" || tag.name == "table"))) {
            pos = lt;
            break;
        }
        if (tag.name == "br") raw.push_back(' ');
        pos = tag.end_pos;
    }
    std::string text = clean_inline(raw);
    for (char& c : text)
        if (c == '\n' || c == '\r') c = ' ';
    return text;
}

// Hard caps for OTSL tables matching models/granite_docling/doclang.cpp to prevent quadratic memory growth.
constexpr size_t kMaxTableRows = 4096;
constexpr size_t kMaxTableCols = 256;
constexpr size_t kMaxTableCells = 65536;

bool otsl_within_limits(size_t next_rows, size_t next_cols) {
    return next_rows <= kMaxTableRows && next_cols <= kMaxTableCols && next_rows * next_cols <= kMaxTableCells;
}

bool is_empty_otsl_cell(std::string_view name) {
    return name == "ecel" || name == "lcel" || name == "ucel" || name == "xcel";
}

std::vector<std::vector<std::string>> parse_otsl_rows(std::string_view s) {
    std::vector<std::vector<std::string>> rows;
    std::vector<std::string> cur;
    size_t max_cols = 0;
    size_t pos = 0;
    while (pos < s.size()) {
        const size_t lt = s.find('<', pos);
        if (lt == std::string_view::npos) break;
        XmlTag tag;
        if (!read_tag(s, lt, tag)) break;
        pos = tag.end_pos;
        if (tag.closing) continue;
        if (tag.name == "nl") {
            if (!cur.empty()) {
                rows.push_back(std::move(cur));
                cur.clear();
                if (!otsl_within_limits(rows.size() + 1, std::max<size_t>(max_cols, 1))) break;
            }
            continue;
        }
        if (!is_otsl_tag(tag.name)) continue;
        const size_t next_cols = std::max(max_cols, cur.size() + 1);
        if (!otsl_within_limits(rows.size() + 1, next_cols)) continue;
        max_cols = next_cols;
        if (is_empty_otsl_cell(tag.name))
            cur.emplace_back();
        else
            cur.push_back(read_otsl_cell_text(s, pos));
    }
    if (!cur.empty() && otsl_within_limits(rows.size() + 1, max_cols)) rows.push_back(std::move(cur));
    return rows;
}

std::string escape_md_cell(std::string_view cell) {
    std::string out;
    out.reserve(cell.size());
    for (const char c : cell) {
        if (c == '|') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

void append_table(std::string_view inner, std::vector<std::string>& md_blocks, std::vector<std::string>& txt_blocks) {
    const auto rows = parse_otsl_rows(inner);
    if (rows.empty()) return;
    size_t cols = 0;
    for (const auto& r : rows) cols = std::max(cols, r.size());
    cols = std::min(cols, kMaxTableCols);
    if (cols == 0) return;
    const size_t row_count = std::min(rows.size(), std::min(kMaxTableRows, kMaxTableCells / cols));
    if (row_count == 0) return;

    std::string md, txt;
    for (size_t ri = 0; ri < row_count; ++ri) {
        md += '|';
        for (size_t ci = 0; ci < cols; ++ci) {
            const std::string_view cell = ci < rows[ri].size() ? std::string_view(rows[ri][ci]) : std::string_view{};
            md += ' ';
            md += escape_md_cell(cell);
            md += " |";
            if (ci > 0) txt += '\t';
            txt += cell;
        }
        md += '\n';
        txt += '\n';
        if (ri == 0) {
            md += '|';
            for (size_t ci = 0; ci < cols; ++ci) md += " --- |";
            md += '\n';
        }
    }
    md_blocks.push_back(trim_sv(md));
    txt_blocks.push_back(trim_sv(txt));
}

bool is_container_tag(std::string_view name) {
    return name == "doclang" || name == "doctag" || name == "ordered_list" || name == "unordered_list" ||
           name == "list" || name == "floating_group" || name == "key_value_region" || name == "form" ||
           name == "page" || name == "body";
}

int parse_heading_level(std::string_view name, std::string_view attrs) {
    if (name == "title") return 1;
    if (name.starts_with("section_header_level_")) {
        const std::string_view tail = name.substr(std::string_view("section_header_level_").size());
        int n = 1;
        std::from_chars(tail.data(), tail.data() + tail.size(), n);
        return std::clamp(n, 1, 6);
    }
    if (name == "heading") {
        const size_t eq = attrs.find("level=");
        if (eq != std::string_view::npos) {
            size_t p = eq + 6;
            if (p < attrs.size() && (attrs[p] == '"' || attrs[p] == '\'')) ++p;
            int n = 1;
            std::from_chars(attrs.data() + p, attrs.data() + attrs.size(), n);
            return std::clamp(n, 1, 6);
        }
        return 1;
    }
    return 0;
}

bool is_text_block_tag(std::string_view name) {
    return name == "text" || name == "paragraph" || name == "form_text" || name == "field_item" ||
           name == "key_value" || name == "caption" || name == "description" || name == "footnote" ||
           name == "page_header" || name == "page_footer" || name == "handwriting";
}

std::string_view find_closing_inner(std::string_view s, size_t start, std::string_view name, size_t& next_pos) {
    int depth = 1;
    size_t pos = start;
    while (pos < s.size()) {
        const size_t lt = s.find('<', pos);
        if (lt == std::string_view::npos) break;
        XmlTag tag;
        if (!read_tag(s, lt, tag)) break;
        if (tag.name == name) {
            if (tag.closing && --depth == 0) {
                next_pos = tag.end_pos;
                return s.substr(start, lt - start);
            }
            if (!tag.closing && !tag.self_close) ++depth;
        }
        pos = tag.end_pos;
    }
    next_pos = s.size();
    return s.substr(start);
}

void emit_block(const XmlTag& tag, std::string_view inner, std::vector<std::string>& md,
                std::vector<std::string>& txt) {
    if (tag.name == "table" || tag.name == "otsl" || tag.name == "tabular") {
        append_table(inner, md, txt);
        return;
    }
    const std::string body = clean_inline(inner);
    if (body.empty()) return;
    if (const int lvl = parse_heading_level(tag.name, tag.attrs); lvl > 0) {
        md.push_back(std::string(static_cast<size_t>(lvl), '#') + " " + body);
        txt.push_back(body);
    } else if (tag.name == "list_item" || tag.name == "list_text") {
        md.push_back("- " + body);
        txt.push_back(body);
    } else if (tag.name == "code") {
        md.push_back("```\n" + body + "\n```");
        txt.push_back(body);
    } else if (tag.name == "formula") {
        md.push_back("$$\n" + body + "\n$$");
        txt.push_back(body);
    } else if (is_text_block_tag(tag.name)) {
        md.push_back(body);
        txt.push_back(body);
    }
}

std::string join_blocks(const std::vector<std::string>& blocks) {
    std::string out;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (i > 0) out += "\n\n";
        out += blocks[i];
    }
    return out;
}

bool is_block_tag(const XmlTag& tag) {
    return parse_heading_level(tag.name, tag.attrs) > 0 || is_text_block_tag(tag.name) || tag.name == "list_item" ||
           tag.name == "list_text" || tag.name == "code" || tag.name == "formula" || tag.name == "table" ||
           tag.name == "otsl" || tag.name == "tabular";
}

}  // namespace

std::string base64_encode(std::string_view bytes) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2) / 3) * 4);
    for (size_t i = 0; i < bytes.size(); i += 3) {
        const uint32_t b0 = static_cast<unsigned char>(bytes[i]);
        const uint32_t b1 = i + 1 < bytes.size() ? static_cast<unsigned char>(bytes[i + 1]) : 0;
        const uint32_t b2 = i + 2 < bytes.size() ? static_cast<unsigned char>(bytes[i + 2]) : 0;
        const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back(i + 1 < bytes.size() ? kTab[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < bytes.size() ? kTab[v & 63] : '=');
    }
    return out;
}

std::string ocr_mime_for_path(const std::string& path) {
    const std::string ext = to_lower_ascii(std::filesystem::path(path).extension().string());
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".webp") return "image/webp";
    if (ext == ".bmp") return "image/bmp";
    if (ext == ".tif" || ext == ".tiff") return "image/tiff";
    if (ext == ".pdf") return "application/pdf";
    return {};
}

OcrPageText convert_doclang(std::string_view raw) {
    const std::string_view body = unwrap_root(raw);
    std::vector<std::string> md, txt;
    size_t pos = 0;
    while (pos < body.size()) {
        const size_t lt = body.find('<', pos);
        if (lt == std::string_view::npos) break;
        XmlTag tag;
        if (!read_tag(body, lt, tag)) break;
        if (tag.name.empty() || tag.closing || tag.self_close || is_container_tag(tag.name) || !is_block_tag(tag)) {
            pos = tag.end_pos;
            continue;
        }
        size_t next = tag.end_pos;
        const std::string_view inner = find_closing_inner(body, tag.end_pos, tag.name, next);
        emit_block(tag, inner, md, txt);
        pos = next;
    }
    if (md.empty()) {
        const std::string plain = clean_inline(body);
        return {plain, plain};
    }
    return {join_blocks(md), join_blocks(txt)};
}

}  // namespace tona::client
