// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Markdown of a page of `tona ocr`, built from the blocks that POST /v1/ocr returns. It follows render_markdown and
// html_table_to_markdown of engine/models/mineru (post_process.cpp, otsl.cpp), which the server uses; the client may
// not include the models, so the rules are repeated here and engine/client/tests/data/ocr_markdown_vectors.json holds
// pages with the server's own Markdown that this code must reproduce byte for byte.
#pragma once

#include <string>

#include "third_party/nlohmann/json.hpp"

namespace tona::client {

// The page in reading order, blocks separated by a blank line, a text block with merge_prev joined to the previous text
// block (with a space unless it holds CJK characters), a table as a pipe table, blocks without content left out.
std::string blocks_to_markdown(const nlohmann::json& blocks);

}  // namespace tona::client
