// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/granite_docling/chat/chat_granite_docling.h"

#include <stdexcept>

namespace tona::server {

namespace {

void push_piece(std::vector<ChatPiece>& out, std::string text, bool content, bool allow_images = false) {
    if (!text.empty()) out.push_back({std::move(text), content, -1, allow_images});
}

const char* canonical_role(const std::string& role) {
    if (role == "system") return "system";
    if (role == "user") return "user";
    if (role == "assistant") return "assistant";
    if (role == "tool") return "tool";
    throw std::invalid_argument("GraniteDoclingFormat: unsupported role '" + role + "'");
}

}  // namespace

std::string format_granite_docling_prompt(const std::vector<std::string>& tasks) {
    if (tasks.empty()) return "<doclang>";
    std::string out = "<doclang> [";
    for (size_t i = 0; i < tasks.size(); ++i) {
        if (i > 0) out += ", ";
        const std::string& t = tasks[i];
        if (!t.empty() && t.front() == '<' && t.back() == '>') {
            out += t;
        } else {
            out += '<';
            out += t;
            out += '>';
        }
    }
    out += ']';
    return out;
}

std::vector<ChatPiece> GraniteDoclingFormat::render_pieces(const std::vector<Message>& msgs, const json&, bool,
                                                           const std::string&) const {
    if (msgs.empty()) throw std::runtime_error("GraniteDoclingFormat: no messages");
    std::vector<ChatPiece> out;
    for (const Message& m : msgs) {
        const char* role = canonical_role(m.role);
        push_piece(out, std::string("<|start_of_role|>") + role + "<|end_of_role|>", false);
        push_piece(out, m.content, true, true);
        push_piece(out, "<|end_of_text|>\n", false);
    }
    push_piece(out, "<|start_of_role|>assistant<|end_of_role|>", false);
    return out;
}

std::unique_ptr<OutputParser> GraniteDoclingFormat::make_parser(bool, const json&) const {
    return std::make_unique<GraniteDoclingParser>();
}

std::vector<OutputParser::Event> GraniteDoclingParser::feed(const std::string& piece) {
    if (piece.empty()) return {};
    return {{Event::text, piece, {}}};
}

void register_chat_granite_docling() {
    static const GraniteDoclingFormat fmt;
    register_chat_format(ChatFamily::GraniteDocling, &fmt);
}

}  // namespace tona::server
