// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deterministic zero-dependency DocLang XML + OTSL table parser for Granite Docling V2.
// Converts DocLang XML (supporting both <location value="N"/> and <loc_N> 0..512 coordinates, headings, paragraphs,
// lists, handwriting spans, and OTSL table cells <fcel>/<ched>/<rhed>/<srow>/<ecel>/<lcel>/<ucel>/<xcel>/<nl>) into
// structured blocks with [0, 1]-normalized page coordinates and JSON output. Recovers cleanly from truncated XML.
#pragma once

#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace tona::doclang {

struct DocBBox {
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    bool valid = false;
};

struct DocTableCell {
    int row = 0;
    int col = 0;
    int row_span = 1;
    int col_span = 1;
    bool is_header = false;
    bool is_row_header = false;
    bool is_section_row = false;
    std::string text;
};

struct DocBlock {
    std::string type;
    int level = 0;
    DocBBox bbox;
    std::string text;
    bool has_handwriting = false;
    std::vector<std::vector<std::string>> rows;
    std::vector<DocTableCell> cells;
};

struct DocPage {
    std::vector<DocBlock> blocks;
    bool truncated = false;
};

// Parse Granite Docling V2 DocLang XML into structured blocks normalized to [0, 1] page coordinates.
// Never throws on malformed or truncated model output; recovers partial blocks and sets DocPage::truncated.
DocPage parse_doclang(std::string_view xml, float grid_size = 512.0f);

// Serialize a parsed DocPage to compact deterministic JSON: {blocks: [{type, bbox, text, rows?, cells?}], truncated}.
std::string docpage_to_json(const DocPage& page);

}  // namespace tona::doclang
