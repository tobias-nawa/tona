// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The plain-text form of the blocks that POST /v1/ocr returns, for `tona ocr --format text`.
#pragma once

#include <string>
#include <string_view>

#include "third_party/nlohmann/json.hpp"

namespace tona::client {

// A table answered as HTML (<table><tr><td>...): one line per row, the cells separated by a tab, entities decoded.
std::string table_html_to_text(std::string_view html);

// The text of the page: the content of every block in the order the server gave it, a table as tab-separated rows,
// the page furniture (header, footer, page number) and blocks without content left out; a block that continues the
// previous one joins it with a space, the others are separated by a blank line.
std::string blocks_to_text(const nlohmann::json& blocks);

}  // namespace tona::client
