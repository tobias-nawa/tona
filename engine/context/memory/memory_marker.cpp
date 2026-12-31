// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/memory/memory_marker.h"

#include <algorithm>

namespace tona::context {

bool take_no_memory_marker(std::vector<Message>& msgs) {
    const auto first = std::find_if(msgs.begin(), msgs.end(), [](const Message& m) { return m.role == "user"; });
    if (first == msgs.end()) return false;
    std::string& text = first->content;
    bool found = false;
    for (size_t at = text.find(kNoMemoryMarker); at != std::string::npos; at = text.find(kNoMemoryMarker, at)) {
        found = true;
        size_t end = at + kNoMemoryMarker.size();
        // One blank or line break after the marker goes with it, so that the text reads as before
        if (end < text.size() && (text[end] == ' ' || text[end] == '\n')) end++;
        text.erase(at, end - at);
    }
    return found;
}

}  // namespace tona::context
