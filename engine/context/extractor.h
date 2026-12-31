// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deterministic verbatim fact, rule, decision, file-state, reversal, and scope extractor for Lookback v2 (#74).
// Runs in pure C++ on every closed section (including short turns) so concrete file paths, symbols, user rules,
// numeric assignments, and reversals cannot be paraphrased away by lossy summarization.
#pragma once

#include <string>
#include <vector>

#include "context/ledger/ledger.h"
#include "context/text.h"

namespace tona::context {

// Extracts verbatim goals, user rules, decisions, open tasks, file-state symbols, value assignments, reversals,
// and scope corrections from one closed section directly into `ledger`.
void extract_section(const std::vector<Message>& section, int section_id, Ledger& ledger);

}  // namespace tona::context
