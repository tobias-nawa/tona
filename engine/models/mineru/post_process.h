// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Clean-up of the block list after reading, and the Markdown of a page. Port of post_process/__init__.py,
// equation_block.py and json2markdown.py of mineru-vl-utils (OpenDataLab, Apache-2.0).
#pragma once

#include <string>
#include <vector>

#include "models/mineru/page_types.h"

namespace tona::mineru {

// Tables to HTML, list items to text, "[Non-Text]" placeholders dropped, equations and inline formulas repaired,
// equation blocks merged into one equation, "\[ ... \]" around every equation, equation_block boxes removed.
std::vector<Block> post_process(std::vector<Block> blocks);

// The page in reading order, blocks separated by a blank line, a text block with merge_prev joined to the previous text
// block (with a space unless it holds CJK characters). Tables are rendered as Markdown pipe tables.
std::string render_markdown(const std::vector<Block>& blocks);

}  // namespace tona::mineru
