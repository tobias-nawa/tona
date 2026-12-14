// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/chat/chat_format.h"

#include <mutex>
#include <stdexcept>
#include <vector>

namespace tona::server {

namespace {

struct ChatEntry {
    ChatFamily family;
    const ChatFormat* format;
};

std::vector<ChatEntry>& entries() {
    static std::vector<ChatEntry> list;
    return list;
}

void ensure_chat_formats_registered() {
    static std::once_flag once;
    std::call_once(once, register_builtin_chat_formats);
}

}  // namespace

std::string ChatFormat::forced_call(const std::string& name) const {
    return name.empty() ? "<tool_call>\n<function=" : "<tool_call>\n<function=" + name + ">\n";
}

std::vector<ChatPiece> ChatFormat::forced_call_pieces(const std::string& name) const {
    if (name.empty()) return {{"<tool_call>\n<function=", false}};
    return {{"<tool_call>\n<function=", false}, {name, true}, {">\n", false}};
}

void register_chat_format(ChatFamily family, const ChatFormat* format) {
    if (!format) throw std::invalid_argument("register_chat_format: null format");
    auto& list = entries();
    for (const ChatEntry& e : list)
        if (e.family == family) throw std::logic_error("ChatFamily registered twice");
    list.push_back({family, format});
}

const ChatFormat& chat_format(ChatFamily family) {
    ensure_chat_formats_registered();
    for (const ChatEntry& e : entries())
        if (e.family == family) return *e.format;
    throw std::logic_error("unhandled ChatFamily");
}

std::string render_chat(const ChatFormat& fmt, const std::vector<Message>& msgs, const json& tools, bool thinking,
                        const std::string& effort) {
    std::string s;
    for (const ChatPiece& p : fmt.render_pieces(msgs, tools, thinking, effort)) s += p.text;
    return s;
}

}  // namespace tona::server
