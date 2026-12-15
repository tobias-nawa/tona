// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <string_view>

#include "base/json_safe.h"
#include "models/ministral3/chat/chat_ministral3.h"

namespace tona::server {

namespace {

constexpr std::string_view kToolCallsTag = "[TOOL_CALLS]";
constexpr std::string_view kArgsTag = "[ARGS]";

void push(std::vector<ChatPiece>& out, std::string text, bool content, bool allow_images = false) {
    if (!text.empty()) out.push_back({std::move(text), content, -1, allow_images});
}

void render_assistant(std::vector<ChatPiece>& out, const Message& m) {
    push(out, m.content, true, true);
    for (const ToolCall& tc : m.calls) {
        push(out, std::string(kToolCallsTag), false);
        push(out, tc.name, true, false);
        push(out, std::string(kArgsTag), false);
        push(out, tc.args.is_null() ? "{}" : to_pyjson(tc.args), true, false);
    }
    push(out, "</s>", false);
}

void parse_tool_segment(std::string_view seg, std::vector<OutputParser::Event>& out, bool& truncated) {
    const size_t ap = seg.find(kArgsTag);
    if (ap == std::string_view::npos) {
        truncated = true;
        return;
    }
    std::string name(seg.substr(0, ap));
    std::string_view arg_sv = seg.substr(ap + kArgsTag.size());
    while (!arg_sv.empty() && (arg_sv.back() == ' ' || arg_sv.back() == '\n' || arg_sv.back() == '\r'))
        arg_sv.remove_suffix(1);
    json parsed = tona::safe_json_parse<json>(arg_sv);
    if (parsed.is_discarded() || !parsed.is_object()) {
        truncated = true;
        return;
    }
    OutputParser::Event ev{OutputParser::Event::tool_call, {}, {}};
    ev.call.name = std::move(name);
    ev.call.args = std::move(parsed);
    out.push_back(std::move(ev));
}

}  // namespace

std::vector<ChatPiece> Mistral3Format::render_pieces(const std::vector<Message>& msgs, const json& tools, bool,
                                                     const std::string&) const {
    std::vector<ChatPiece> out;
    push(out, "<s>", false);
    size_t i = 0;
    if (!msgs.empty() && msgs[0].role == "system") {
        push(out, "[SYSTEM_PROMPT]", false);
        push(out, msgs[0].content, true, true);
        push(out, "[/SYSTEM_PROMPT]", false);
        i = 1;
    }
    if (!tools.is_null() && tools.is_array() && !tools.empty()) {
        push(out, "[AVAILABLE_TOOLS]", false);
        push(out, to_pyjson(tools), true, false);
        push(out, "[/AVAILABLE_TOOLS]", false);
    }
    for (; i < msgs.size(); ++i) {
        const Message& m = msgs[i];
        if (m.role == "user") {
            push(out, "[INST]", false);
            push(out, m.content, true, true);
            push(out, "[/INST]", false);
        } else if (m.role == "assistant") {
            render_assistant(out, m);
        } else if (m.role == "tool") {
            push(out, "[TOOL_RESULTS]", false);
            push(out, m.content, true, true);
            push(out, "[/TOOL_RESULTS]", false);
        }
    }
    return out;
}

std::unique_ptr<OutputParser> Mistral3Format::make_parser(bool, const json&) const {
    return std::make_unique<Mistral3Parser>();
}

std::string Mistral3Format::think_close(bool with_message) const { return with_message ? "\n[/THINK]\n" : "[/THINK]"; }

std::string Mistral3Format::forced_call(const std::string& name) const {
    return name.empty() ? std::string(kToolCallsTag) : std::string(kToolCallsTag) + name + std::string(kArgsTag);
}

std::vector<ChatPiece> Mistral3Format::forced_call_pieces(const std::string& name) const {
    if (name.empty()) return {{std::string(kToolCallsTag), false}};
    return {{std::string(kToolCallsTag), false}, {name, true}, {std::string(kArgsTag), false}};
}

std::vector<OutputParser::Event> Mistral3Parser::feed(const std::string& piece) {
    std::vector<Event> out;
    buf_ += piece;
    if (in_tools_) return out;
    const size_t pos = buf_.find(kToolCallsTag);
    if (pos != std::string::npos) {
        if (pos > 0) out.push_back({Event::text, buf_.substr(0, pos), {}});
        buf_.erase(0, pos);
        in_tools_ = true;
        return out;
    }
    // Hold back at most kToolCallsTag.size() - 1 bytes so a split [TOOL_CALLS] tag is never leaked as text.
    const size_t hold = kToolCallsTag.size() - 1;
    if (buf_.size() > hold) {
        const size_t emit = buf_.size() - hold;
        out.push_back({Event::text, buf_.substr(0, emit), {}});
        buf_.erase(0, emit);
    }
    return out;
}

std::vector<OutputParser::Event> Mistral3Parser::finish() {
    std::vector<Event> out;
    if (!in_tools_) {
        if (!buf_.empty()) out.push_back({Event::text, std::move(buf_), {}});
        buf_.clear();
        return out;
    }
    size_t pos = 0;
    while (pos < buf_.size()) {
        const size_t tag = buf_.find(kToolCallsTag, pos);
        if (tag == std::string::npos) break;
        const size_t body = tag + kToolCallsTag.size();
        const size_t next = buf_.find(kToolCallsTag, body);
        const size_t end = next == std::string::npos ? buf_.size() : next;
        parse_tool_segment(std::string_view(buf_).substr(body, end - body), out, truncated_);
        pos = end;
    }
    buf_.clear();
    return out;
}

void register_chat_ministral3() {
    static const Mistral3Format fmt;
    register_chat_format(ChatFamily::Mistral3, &fmt);
}

}  // namespace tona::server
