// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A table that continues on the next page of `tona ocr`, joined to the table before it. The rule is the one of
// app/internal/documents/ocr_table_join.go; both read data/contracts/vectors/ocr_table_join.json.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "third_party/nlohmann/json.hpp"

namespace tona::client {

// The cells of an HTML table (<tr>, <th>, <td> with colspan and rowspan) as rows of texts, and its width in columns.
struct HtmlTable {
    std::vector<std::vector<std::string>> rows;  // cell texts per row, tags removed, entities decoded
    std::vector<std::vector<int>> cols;          // the column each cell starts in
    std::vector<size_t> row_begin;               // offset of each row's <tr> in the HTML
    int num_cols = 0;
};
HtmlTable parse_html_table(std::string_view html);

// The result of a join, so the caller can patch the Markdown of the two pages.
struct TableJoin {
    bool joined = false;
    std::string joined_pipe_table;  // the whole table as a pipe table (header row, separator, data rows)
};

// Joins the table that ends the first page with the one that starts the second when the second continues the first:
// the data rows of the second move into the first (a header row repeated at the top is dropped once) and the second
// table leaves its page. Both arguments are the "blocks" arrays of POST /v1/ocr.
TableJoin join_continued_table(nlohmann::json& prev_blocks, nlohmann::json& cur_blocks);

// Applies a join to the Markdown of the two pages: the pipe table that ends the first replaces by the joined one and
// the pipe table that starts the second is removed. A page without a pipe table keeps its Markdown.
void join_markdown_tables(std::string& prev_markdown, std::string& cur_markdown, const std::string& joined_pipe_table);

}  // namespace tona::client
