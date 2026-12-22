// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Structured JSON diff summary requests, deterministic artifact trails, extractive digests, and superseded-line
// scrubbing for Lookback v2 (#74).
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "context/text.h"

namespace tona::context {

// Builds a system + user prompt asking the model for a strict JSON ledger diff + concise section summary
// matching ledger_diff_json_schema().
std::vector<Message> summary_request(const std::vector<Message>& section, const std::string& ledger_listing,
                                     size_t transcript_chars, const std::string& previous = "");

// Splits a section into runs of whole messages of about `chunk_tokens` tokens (a message above that is a run of its
// own), as [first, last) message ranges. `chunk_tokens` 0 gives the whole section as one run. Every run is summarized
// by its own short request, so that a pause too short for the whole section still finishes some of it.
std::vector<std::pair<size_t, size_t>> section_chunks(const std::vector<Message>& section, size_t chunk_tokens,
                                                      const TokenCounter& count);

// Files edited and read, commands run, and error lines extracted deterministically from tool calls and results.
std::string artifact_trail(const std::vector<Message>& section);

// High-signal extractive summary without a model call (request, decisions/reversals, last assistant turn, trail).
std::string digest(const std::vector<Message>& section);

// Scope path of a section from a "Scope:" line or the first edited/read file directory.
std::string scope_of(const std::string& summary, const std::vector<Message>& section);

// Replaces any line in a historical section summary that mentions a superseded anchor with "[superseded by <id>]"
// so stale rules or values never leak back into the active prompt.
std::string scrub_superseded(const std::string& text,
                             const std::unordered_map<std::string, std::string>& superseded_anchors);

}  // namespace tona::context
