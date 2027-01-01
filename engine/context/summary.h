// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Structured JSON diff summary requests, deterministic artifact trails, extractive digests, and superseded-line
// scrubbing for Lookback v2 (#74).
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "context/ledger/ledger.h"
#include "context/text.h"

namespace tona::context {

// Builds a system + user prompt asking the model for a strict JSON ledger diff + concise section summary
// matching ledger_diff_json_schema().
std::vector<Message> summary_request(const std::vector<Message>& section, const std::string& ledger_listing,
                                     size_t transcript_chars, const std::string& previous = "");

// Tokens the model may write for one section summary (the max_tokens of the request)
inline constexpr size_t kSummaryAnswerTokens = 1024;

// The summary prompt asks for at most this many words; a word of a summary (paths, identifiers, numbers) takes about
// kTokensPerSummaryWord tokens, and the answer has the key and the braces around it.
inline constexpr size_t kSummaryWords = 60;
inline constexpr size_t kTokensPerSummaryWord = 3;
inline constexpr size_t kSummaryOnlyTokens = kSummaryWords * kTokensPerSummaryWord + 16;

// The request of the retry after a cut or broken summary answer: the same conversation with a last line that asks for
// the summary text alone (the answer has no ledger items).
std::vector<Message> summary_only_request(const std::vector<Message>& summary_request);

// Tokens the words call may write: kMaxDiffSearchWords words of about four tokens (the longest are identifiers) plus
// the quote and comma around each, and the two keys with the braces.
inline constexpr size_t kWordsAnswerTokens = kMaxDiffSearchWords * 6 + 16;

// Up to kSampleMessages user messages of the session, spread from the first to the last, each clipped to
// kSampleChars: the prompt cost is about kSampleMessages * kSampleChars / 4 tokens. Memory only, never stored.
inline constexpr size_t kSampleMessages = 3;
inline constexpr size_t kSampleChars = 160;
std::string user_language_sample(const std::vector<Message>& msgs);

// The second call of a section: the summary conversation goes on (the request, the model's answer, then a short
// instruction), so that the section stays in the cache and only the instruction is computed. The model writes the terms
// a person would type to find the section, once in English and once in the language of the sample.
std::vector<Message> words_request(const std::vector<Message>& summary_request, const std::string& answer,
                                   const std::string& user_sample);

// The summary request of a chunk with the ledger listing clipped to what is left of the window (n_ctx) after the
// request without a listing and the answer: the listing never makes the request too large for the window.
std::vector<Message> summary_request_in(const std::vector<Message>& section, const Ledger& ledger,
                                        size_t transcript_chars, const std::string& previous, size_t n_ctx,
                                        const TokenCounter& count);

// The active ledger items as the listing of a summary request, within `room_tokens`: pinned items and rules first, then
// the items whose words fit the text of the section (an item the model has to supersede is one that the section talks
// about), then the rest. Items that are left out stay active and unchanged.
std::string ledger_listing_for(const Ledger& ledger, std::string_view section_text, size_t room_tokens,
                               const TokenCounter& count);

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
