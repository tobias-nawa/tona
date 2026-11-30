// Text helpers of the context module: hashing, terms for ranking, anchors (paths, symbols, error lines) and the
// transcript form of a message. Pure functions, no state.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "server/chat.h"

namespace tona::context {

using Message = server::Message;
using ToolCall = server::ToolCall;
// Number of model tokens of a text; the server passes the tokenizer, tests a character estimate
using TokenCounter = std::function<size_t(const std::string&)>;

uint64_t hash64(std::string_view s, uint64_t seed = 1469598103934665603ULL);
uint64_t hash_message(const Message& m);

// Lowercase words of identifiers and prose: letters, digits and '_', split at every other character; words of one
// character and pure numbers are dropped
std::vector<std::string> terms(std::string_view text);

// Things an agent must still find after a compaction: file paths, identifiers with '_' or inner capitals or "::" or
// "()", and lines that report an error. Distinct, in order of first occurrence, at most max.
std::vector<std::string> anchors(std::string_view text, size_t max);

// Paths named by the arguments of a tool call (file_path, path, filePath, ...), in order
std::vector<std::string> call_paths(const server::ToolCall& c);

// First n bytes of s (cut at a UTF-8 boundary); "..." marks a cut
std::string clip(std::string_view s, size_t n);
// Head and tail of s around "[... N bytes left out ...]" when longer than head + tail
std::string clip_middle(std::string_view s, size_t head, size_t tail);

// One message as a line block: "[user] ...", "[assistant] ...", "[call] name(args)", "[result] ...". Results and
// arguments are clipped to result_chars (head and tail).
std::string transcript(const Message& m, size_t result_chars);

}  // namespace tona::context
