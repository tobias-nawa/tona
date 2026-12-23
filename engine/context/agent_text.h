// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a client writes into the user's turn on its own is not the user's: Lookback (extractor) and project memory
// (memory_words) cut it with this one function before they read a sentence.
#pragma once

#include <string>

namespace tona::context {

// The text without its <system-reminder> blocks (git status, date, attribution, file notes, hook output). An unclosed
// block runs to the end of the message.
std::string without_agent_reminders(const std::string& text);

}  // namespace tona::context
