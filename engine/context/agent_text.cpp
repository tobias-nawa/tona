// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/agent_text.h"

#include <array>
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

namespace {

struct QuotePair {
    std::string_view open;
    std::string_view close;
};

constexpr std::array<QuotePair, 8> kQuotePairs = {{{"\"", "\""},
                                                   {"\xe2\x80\x9c", "\xe2\x80\x9d"},
                                                   {"\xe2\x80\x9e", "\xe2\x80\x9c"},
                                                   {"\xc2\xab", "\xc2\xbb"},
                                                   {"\xe2\x80\xb9", "\xe2\x80\xba"},
                                                   {"\xe3\x80\x8c", "\xe3\x80\x8d"},
                                                   {"\xe3\x80\x8e", "\xe3\x80\x8f"},
                                                   {"\xe2\x80\x98", "\xe2\x80\x99"}}};

std::string_view trimmed(std::string_view s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string_view::npos) return {};
    return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

}  // namespace

std::string without_enclosing_quotes(const std::string& text) {
    const std::string_view t = trimmed(text);
    for (const QuotePair& q : kQuotePairs) {
        if (t.size() < q.open.size() + q.close.size() || !t.starts_with(q.open) || !t.ends_with(q.close)) continue;
        const std::string_view inner = t.substr(q.open.size(), t.size() - q.open.size() - q.close.size());
        // The span must be the whole message: no mark of the pair inside (two quoted parts, an apostrophe, a quote
        // within the quote), otherwise only a part is quoted
        if (inner.contains(q.close) || (q.open == q.close && inner.contains(q.open))) continue;
        return std::string(inner);
    }
    return text;
}

}  // namespace tona::context
