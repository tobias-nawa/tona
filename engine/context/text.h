// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Text helpers for engine-side context compaction: hashing, tokenization for BM25, verbatim anchor extraction, and
// UTF-8-safe clipping. No GPU or server dependency.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "models/chat/chat_format.h"

namespace tona::context {

using server::json;
using server::Message;
using server::ToolCall;
using TokenCounter = std::function<size_t(const std::string&)>;

uint64_t hash64(std::string_view data, uint64_t seed = 14695981039346656037ULL);
uint64_t hash_message(const Message& m);
uint64_t prefix_hash(const std::vector<uint64_t>& hashes, size_t n);
size_t message_tokens(const Message& m, const TokenCounter& count);

std::string trim(std::string_view s);
std::string to_lower(std::string_view s);
std::vector<std::string> split_lines(std::string_view text);

// How the words of a text are formed for recall. All off: the plain words (the default of every caller).
struct TermOptions {
    bool split_identifiers = false;  // snake_case and camelCase words also give their parts (retry_limit: retry, limit)
    bool stem = false;               // light English stemming (limits, limited, limiting: limit)
    bool unicode = false;  // words of any script: UTF-8 letters, case folding, character pairs for Han/kana/Thai
    bool operator==(const TermOptions&) const = default;
};

// Length of a word in code points, and how many code points two words share at their start
size_t code_points(std::string_view w);
size_t common_start(std::string_view a, std::string_view b);

// The words recall uses unless told otherwise: identifier parts and words of any script (#1637)
inline constexpr TermOptions kRecallTerms{true, false, true};

// Normalized lowercase words (length >= 3, stop words excluded) for BM25 and overlap scoring
std::vector<std::string> terms(std::string_view text);
std::vector<std::string> terms(std::string_view text, const TermOptions& opts);
// Sorted unique terms of the messages [first, last) (content and tool-call arguments): the recall index of a section
std::vector<std::string> section_terms(const std::vector<Message>& msgs, size_t first, size_t last,
                                       const TermOptions& opts = {});
// A term that comes from search words (written by the model, or the text of a summary) carries this first byte, so that
// it matches a request word exactly only and never by a shared start; words the section text holds already add nothing
inline constexpr char kSearchMark = '\x01';
// Adds the terms of search words to the sorted unique terms of a section
void add_search_terms(std::vector<std::string>& sorted_terms, const std::vector<std::string>& words,
                      const TermOptions& opts);
// Verbatim high-signal anchors: file paths, snake/camel identifiers, error lines, CLI flags
std::vector<std::string> anchors(std::string_view text, size_t max_anchors = 64);
// File paths referenced in a tool call's arguments
std::vector<std::string> call_paths(const ToolCall& c);

// UTF-8-safe clipping from the end or middle
std::string clip(std::string_view s, size_t max_bytes);
std::string clip_middle(std::string_view s, size_t head_bytes, size_t tail_bytes);
// The text a recall search starts from: the newest user message and everything after it, clipped
std::string current_request(const std::vector<Message>& msgs);
// Term sets (sorted, unique) of the user messages. With `skip_newest` the newest one is left out: it is the request
// itself, whose words must not count against it.
std::vector<std::vector<std::string>> request_term_sets(const std::vector<Message>& msgs, const TermOptions& opts,
                                                        bool skip_newest);
// Compact readable transcript of one message (with tool calls and clipped tool output)
std::string transcript(const Message& m, size_t result_chars = 1500);

}  // namespace tona::context
