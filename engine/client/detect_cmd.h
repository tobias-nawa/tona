// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona detect [--model FILE.gguf] [--first N] [--json] <file|->...`: does a text carry the Tona mark
// (watermark/mark.h)? Reads the text, tokenizes it with the tokenizer of each installed model (or the one named by
// --model), counts the mark bits and prints the score, the token count and a plain verdict with the false-positive
// rate. No server, no key to give: the project key is compiled in. Part of the AI Act Art. 50(2) marking
// (research/88-text-watermark.md).
#pragma once

#include <cstddef>
#include <iosfwd>
#include <string>
#include <vector>

#include "client/commands/commands.h"

namespace tona::client {

// Reads text from `in` in bounded chunks, failing once `max_bytes` is exceeded or on a stream read error.
bool read_detect_stream(std::istream& in, size_t max_bytes, std::string& out, std::string& err);

// args: the words after `detect`. Exit codes as in commands.h: 0 ran (the verdict is in the output), 1 no tokenizer or
// unreadable input, 2 usage.
int run_detect(const Env& env, const std::vector<std::string>& args, Io& io);

}  // namespace tona::client
