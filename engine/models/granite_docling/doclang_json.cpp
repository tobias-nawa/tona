// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Zero-dependency deterministic JSON serializer for parsed Granite Docling V2 DocPage structures.
#include <cstdio>
#include <string>
#include <string_view>

#include "models/granite_docling/doclang.h"

namespace tona::doclang {

namespace {

void append_json_string(std::string& out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void append_float6(std::string& out, float v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6f", static_cast<double>(v));
    out += buf;
}

void append_table_json(std::string& out, const DocBlock& b) {
    out += ",\"rows\":[";
    for (size_t r = 0; r < b.rows.size(); ++r) {
        if (r > 0) out.push_back(',');
        out.push_back('[');
        for (size_t c = 0; c < b.rows[r].size(); ++c) {
            if (c > 0) out.push_back(',');
            append_json_string(out, b.rows[r][c]);
        }
        out.push_back(']');
    }
    out += "],\"cells\":[";
    for (size_t i = 0; i < b.cells.size(); ++i) {
        const DocTableCell& c = b.cells[i];
        if (i > 0) out.push_back(',');
        out += "{\"row\":" + std::to_string(c.row) + ",\"col\":" + std::to_string(c.col) +
               ",\"row_span\":" + std::to_string(c.row_span) + ",\"col_span\":" + std::to_string(c.col_span) +
               ",\"header\":" + (c.is_header ? "true" : "false") + ",\"text\":";
        append_json_string(out, c.text);
        out.push_back('}');
    }
    out.push_back(']');
}

}  // namespace

std::string docpage_to_json(const DocPage& page) {
    std::string out = "{\"blocks\":[";
    for (size_t i = 0; i < page.blocks.size(); ++i) {
        const DocBlock& b = page.blocks[i];
        if (i > 0) out.push_back(',');
        out += "{\"type\":";
        append_json_string(out, b.type);
        if (b.level > 0) out += ",\"level\":" + std::to_string(b.level);
        if (b.bbox.valid) {
            out += ",\"bbox\":[";
            append_float6(out, b.bbox.x0);
            out.push_back(',');
            append_float6(out, b.bbox.y0);
            out.push_back(',');
            append_float6(out, b.bbox.x1);
            out.push_back(',');
            append_float6(out, b.bbox.y1);
            out.push_back(']');
        }
        if (b.has_handwriting) out += ",\"handwriting\":true";
        out += ",\"text\":";
        append_json_string(out, b.text);
        if (!b.rows.empty()) append_table_json(out, b);
        out.push_back('}');
    }
    out += "],\"truncated\":";
    out += page.truncated ? "true" : "false";
    out.push_back('}');
    return out;
}

}  // namespace tona::doclang
