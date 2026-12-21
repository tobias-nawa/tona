// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Layout answer of the page model: parsing and clean-up of the block list. Port of mineru-vl-utils (OpenDataLab,
// Apache-2.0, mineru_client.py: parse_layout_output, _deduplicate_layout_blocks, _filter_table_internal_layout_blocks).
#pragma once

#include <set>
#include <string>
#include <vector>

#include "models/mineru/page_types.h"

namespace tona::mineru {

// True for the block names the model may emit (BLOCK_TYPES of mineru-vl-utils).
bool is_block_type(const std::string& name);

// Share of `inner` that lies inside `outer`.
double cover_ratio(const double* inner, const double* outer);

// Reads "<|box_start|>x0 y0 x1 y1<|box_end|><|ref_start|>type<|ref_end|><|rotate_up|>..." lines (coordinates 0..1000).
// Drops invalid boxes, unknown types and inline formulas, turns "unknown" into "image", removes duplicate boxes of
// the same type and angle (IoU > 0.9) and text, equation and equation_block boxes that lie inside a table.
std::vector<Block> parse_layout(const std::string& answer);

// Indices of the blocks of `candidate_types` that a block of `container_types` covers by at least `threshold`.
std::set<size_t> covered_indices(const std::vector<Block>& blocks, const std::set<std::string>& candidate_types,
                                 const std::set<std::string>& container_types, double threshold = 0.9);

}  // namespace tona::mineru
