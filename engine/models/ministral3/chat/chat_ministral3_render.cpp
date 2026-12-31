// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <string_view>

#include "base/json_safe.h"
#include "models/ministral3/chat/chat_ministral3.h"

namespace tona::server {

namespace {

constexpr std::string_view kToolCallsTag = "[TOOL_CALLS]";
constexpr std::string_view kArgsTag = "[ARGS]";
constexpr std::string_view kThinkOpen = "[THINK]", kThinkClose = "[/THINK]";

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
    std::string system;
    for (; i < msgs.size() && (msgs[i].role == "system" || msgs[i].role == "developer"); ++i) {
        if (!system.empty() && !msgs[i].content.empty()) system += "\n\n";
        system += msgs[i].content;
    }
    if (i > 0) {
        push(out, "[SYSTEM_PROMPT]", false);
        push(out, std::move(system), true, true);
        push(out, "[/SYSTEM_PROMPT]", false);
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

std::unique_ptr<OutputParser> Mistral3Format::make_parser(bool, const json& tools) const {
    return gate_tool_calls(std::make_unique<Mistral3Parser>(tools), tools);
}

std::string Mistral3Format::think_close(bool with_message) const { return with_message ? "\n[/THINK]\n" : "[/THINK]"; }

std::string Mistral3Format::forced_call(const std::string& name) const {
    return name.empty() ? std::string(kToolCallsTag) : std::string(kToolCallsTag) + name + std::string(kArgsTag);
}

std::vector<ChatPiece> Mistral3Format::forced_call_pieces(const std::string& name) const {
    if (name.empty()) return {{std::string(kToolCallsTag), false}};
    return {{std::string(kToolCallsTag), false}, {name, true}, {std::string(kArgsTag), false}};
}

// Text goes out as reasoning inside [THINK]...[/THINK] (the tags themselves are dropped) and as answer text outside
void Mistral3Parser::emit_text(std::vector<Event>& out, std::string s) const {
    if (s.empty()) return;
    out.push_back({in_think_ ? Event::thinking : Event::text, std::move(s), {}});
}

// Length of the tail of buf_ that may still grow into one of the tags. They start with the ASCII '[', so a cut there
// never lands inside a multi-byte UTF-8 sequence and ordinary text streams without delay.
size_t Mistral3Parser::partial_tag_len() const {
    size_t hold = 0;
    for (const std::string_view tag : {kToolCallsTag, kThinkOpen, kThinkClose})
        for (size_t k = std::min(tag.size() - 1, buf_.size()); k > hold; --k)
            if (std::string_view(buf_).substr(buf_.size() - k) == tag.substr(0, k)) {
                hold = k;
                break;
            }
    return hold;
}

std::vector<OutputParser::Event> Mistral3Parser::feed(const std::string& piece) {
    std::vector<Event> out;
    buf_ += piece;
    while (true) {
        if (in_tools_) {
            if (!held_in_think_) return out;
            const size_t e = buf_.find(kThinkClose);
            if (e == std::string::npos) return out;
            // The block closed before the output ended: the tag was only text of the thinking
            emit_text(out, buf_.substr(0, e));
            buf_.erase(0, e + kThinkClose.size());
            in_tools_ = held_in_think_ = in_think_ = false;
            continue;
        }
        size_t pos = std::string::npos;
        std::string_view tag;
        for (const std::string_view t : {kToolCallsTag, kThinkOpen, kThinkClose})
            if (const size_t p = buf_.find(t); p < pos) pos = p, tag = t;
        if (pos == std::string::npos) {
            emit_text(out, buf_.substr(0, buf_.size() - partial_tag_len()));
            buf_.erase(0, buf_.size() - partial_tag_len());
            return out;
        }
        emit_text(out, buf_.substr(0, pos));
        if (tag == kToolCallsTag) {
            buf_.erase(0, pos);
            in_tools_ = true;
            held_in_think_ = in_think_;
            if (!held_in_think_) return out;
            continue;
        }
        in_think_ = tag == kThinkOpen;
        buf_.erase(0, pos + tag.size());
    }
}

bool Mistral3Parser::offers(const std::string& name) const {
    for (const auto& t : tools_) {
        const auto fn_it = t.find("function");
        const json& fn = fn_it != t.end() ? *fn_it : t;
        if (fn.is_object() && fn.contains("name") && fn["name"] == name) return true;
    }
    return false;
}

std::vector<OutputParser::Event> Mistral3Parser::finish() {
    std::vector<Event> out;
    if (!in_tools_) {
        emit_text(out, std::move(buf_));
        buf_.clear();
        return out;
    }
    size_t pos = 0;
    bool bad = false;
    std::vector<Event> calls;
    while (pos < buf_.size()) {
        const size_t tag = buf_.find(kToolCallsTag, pos);
        if (tag == std::string::npos) break;
        const size_t body = tag + kToolCallsTag.size();
        const size_t next = buf_.find(kToolCallsTag, body);
        const size_t end = next == std::string::npos ? buf_.size() : next;
        parse_tool_segment(std::string_view(buf_).substr(body, end - body), calls, bad);
        pos = end;
    }
    if (held_in_think_) {
        // Inside an unclosed [THINK] block only a complete call to an offered tool at the end is a call
        bool all_offered = !calls.empty() && !bad;
        for (const Event& e : calls) all_offered = all_offered && offers(e.call.name);
        if (!all_offered) {
            emit_text(out, std::move(buf_));
            buf_.clear();
            return out;
        }
    }
    truncated_ = truncated_ || bad;
    for (Event& e : calls) out.push_back(std::move(e));
    buf_.clear();
    return out;
}

void register_chat_ministral3() {
    static const Mistral3Format fmt;
    register_chat_format(ChatFamily::Mistral3, &fmt);
}

}  // namespace tona::server
