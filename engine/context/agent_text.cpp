// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/agent_text.h"

#include <string_view>

namespace tona::context {

std::string without_agent_reminders(const std::string& text) {
    constexpr std::string_view kOpen = "<system-reminder>";
    constexpr std::string_view kClose = "</system-reminder>";
    std::string out;
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t open = text.find(kOpen, pos);
        if (open == std::string::npos) {
            out.append(text, pos, std::string::npos);
            break;
        }
        out.append(text, pos, open - pos);
        const size_t close = text.find(kClose, open);
        if (close == std::string::npos) break;
        pos = close + kClose.size();
    }
    return out;
}

}  // namespace tona::context
