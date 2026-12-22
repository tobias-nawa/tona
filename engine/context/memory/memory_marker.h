// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// [tona:no-memory] (#1642): a conversation whose first user message holds the marker gets no project memory and adds
// nothing to it. The marker can only take away. The engine removes it from every request of the conversation, so the
// model never reads it, and the prompt stays the same from one request to the next.
#pragma once

#include <string_view>
#include <vector>

#include "context/text.h"

namespace tona::context {

inline constexpr std::string_view kNoMemoryMarker = "[tona:no-memory]";

// True when the first user message holds the marker; the marker is cut out of that message. Messages of the tools, the
// assistant and the system, and later user messages, are never looked at: a page or a file that holds the marker does
// nothing.
bool take_no_memory_marker(std::vector<Message>& msgs);

}  // namespace tona::context
