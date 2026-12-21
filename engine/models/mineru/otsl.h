// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Table answers of the page model: OTSL (optimized table structure language) to HTML, and HTML to a Markdown table.
#pragma once

#include <string>

namespace tona::mineru {

// OTSL (<fcel>, <ecel>, <lcel>, <ucel>, <xcel>, <nl>) to an HTML table with rowspan and colspan. A string that is
// already an HTML table is returned as it is; text without table tokens gives "". Port of otsl2html.py of
// mineru-vl-utils (OpenDataLab, Apache-2.0, derived from docling-core).
std::string otsl_to_html(const std::string& otsl);

// HTML table (as produced above) to a Markdown pipe table: the first row is the header, a cell with a span is followed
// by empty cells, the entities of html.escape are undone and "|" is escaped. "" when the text holds no <tr> row.
std::string html_table_to_markdown(const std::string& html);

}  // namespace tona::mineru
