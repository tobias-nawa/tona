// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chat template rendering of Kolibri 1.1: the GGUF's template reimplemented as pieces. Every deviation is a bug
// (tests/chat_vs_jinja.py compares byte for byte), so its quirks stay: content is never trimmed (assistant content
// loses leading newlines, reasoning loses surrounding newlines), the system block is always written, a role it does not
// know is skipped, and only answers after the last user query keep their thinking block.
#include <stdexcept>

#include "models/chat/chat_segments.h"
#include "models/chat/chat_util.h"
#include "models/kolibri1/chat/chat_kolibri.h"

namespace tona::server {

namespace {

constexpr const char* kToolsIntro =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function "
    "signatures within <tools></tools> XML tags:\n<tools>";
constexpr const char* kToolsFormat =
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
    "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
    "<args-json-object>}\n</tool_call>";

std::string reasoning_sentence(bool thinking, const std::string& effort) {
    if (!thinking || effort == "none")
        return "Reasoning is disabled. Proceed straight to answering according to the user's instructions.";
    if (effort == "minimal" || effort == "low")
        return "Reasoning effort is set to low. Think briefly through only the essential steps in the user's language, "
               "then proceed directly to the answer.";
    if (effort == "medium")
        return "Reasoning effort is set to medium. Think through the task methodically in the user's language, check "
               "key assumptions, and provide a well-supported answer.";
    return "Reasoning effort is set to high. Think carefully through the task in the user's language, validate key "
           "assumptions, consider plausible alternatives, and prioritize correctness and clarity.";
}

std::string strip_newlines(const std::string& s, bool left, bool right) {
    size_t a = 0, b = s.size();
    while (left && a < b && s[a] == '\n') a++;
    while (right && b > a && s[b - 1] == '\n') b--;
    return s.substr(a, b - a);
}

void render_system(Segments& b, const Message* system, const std::string& sentence, const json& tools) {
    b.scaffold("<|im_start|>system\n");
    if (system) b.content(system->content);
    b.scaffold(std::string(system ? "\n\n" : "") + "# Reasoning effort\n\n" + sentence);
    if (tools.is_array() && !tools.empty()) {
        b.scaffold(std::string("\n\n") + kToolsIntro);
        for (const auto& t : tools) b.scaffold("\n"), b.value(to_pyjson(t));
        b.scaffold(kToolsFormat);
    }
    b.scaffold("<|im_end|>\n");
}

// The reasoning and the answer of a message that has no reasoning field: the template splits the content at </think>
void split_think(Message& m) {
    const size_t e = m.content.find("</think>");
    if (!m.reasoning.empty() || e == std::string::npos) return;
    const std::string head = strip_newlines(m.content.substr(0, e), false, true);
    const size_t s = head.rfind("<think>");
    m.reasoning = strip_newlines(s == std::string::npos ? head : head.substr(s + 7), true, false);
    m.content = strip_newlines(m.content.substr(e + 8), true, false);
}

void render_assistant(Segments& b, Message m, bool keep_think) {
    const bool reasoning_from_content = m.reasoning.empty() && m.content.contains("</think>");
    split_think(m);
    b.scaffold("<|im_start|>assistant\n");
    if (keep_think) {
        b.scaffold("<think>\n");
        if (!trim(m.reasoning).empty()) {
            const std::string r = strip_newlines(m.reasoning, true, true);
            if (reasoning_from_content)
                b.content(r);
            else
                b.value(r);
        }
        b.scaffold("\n</think>\n\n");
    }
    b.content(strip_newlines(m.content, true, false));
    for (size_t k = 0; k < m.calls.size(); k++) {
        const ToolCall& c = m.calls[k];
        if (k > 0 || !m.content.empty()) b.scaffold("\n");
        b.scaffold("<tool_call>\n{\"name\": \"");
        b.value(c.name);
        b.scaffold(R"(", "arguments": )");
        b.value(c.args.is_string() ? c.args.get<std::string>() : to_pyjson(c.args));
        b.scaffold("}\n</tool_call>");
    }
    b.scaffold("<|im_end|>\n");
}

// Index of the last user message that is not a tool result in disguise; answers after it keep their thinking
int64_t last_query_index(const std::vector<Message>& msgs) {
    for (int64_t i = (int64_t)msgs.size() - 1; i >= 0; i--) {
        const Message& m = msgs[i];
        if (m.role == "user" &&
            !(starts_with(m.content, "<tool_response>") && ends_with(m.content, "</tool_response>")))
            return i;
    }
    return (int64_t)msgs.size() - 1;
}

void render_message(Segments& b, const std::vector<Message>& msgs, size_t i, int64_t last_query) {
    const Message& m = msgs[i];
    if (m.role == "user" || (m.role == "system" && i > 0)) {
        b.scaffold("<|im_start|>" + m.role + "\n"), b.content(m.content), b.scaffold("<|im_end|>\n");
    } else if (m.role == "assistant") {
        render_assistant(b, m, (int64_t)i > last_query);
    } else if (m.role == "tool") {
        if (i == 0 || msgs[i - 1].role != "tool") b.scaffold("<|im_start|>user");
        b.scaffold("\n<tool_response>\n"), b.content(m.content), b.scaffold("\n</tool_response>");
        if (i + 1 == msgs.size() || msgs[i + 1].role != "tool") b.scaffold("<|im_end|>\n");
    }
}

}  // namespace

std::vector<ChatPiece> KolibriFormat::render_pieces(const std::vector<Message>& msgs, const json& tools, bool thinking,
                                                    const std::string& effort) const {
    if (msgs.empty()) throw std::runtime_error("no messages");
    const bool disabled = !thinking || effort == "none";
    Segments b{"<|im_start|>", "<|im_end|>",   "<think>",         "</think>",
               "<tool_call>",  "</tool_call>", "<tool_response>", "</tool_response>"};
    render_system(b, msgs[0].role == "system" ? msgs.data() : nullptr, reasoning_sentence(thinking, effort), tools);
    const int64_t last_query = last_query_index(msgs);
    for (size_t i = 0; i < msgs.size(); i++) render_message(b, msgs, i, last_query);
    b.scaffold("<|im_start|>assistant\n");
    if (disabled) b.scaffold("<think>\n\n</think>\n\n");
    return b.pieces();
}

std::unique_ptr<OutputParser> KolibriFormat::make_parser(bool thinking, const json& tools) const {
    return std::make_unique<KolibriParser>(thinking, tools);
}

// Without a trained sentence for Kolibri, closing the block is all that is known
std::string KolibriFormat::think_close(bool) const { return "\n</think>\n\n"; }

std::vector<OutputParser::Event> KolibriParser::feed(const std::string& piece) {
    if (opened_) return inner_.feed(piece);
    head_ += piece;
    size_t a = 0;
    while (a < head_.size() && is_ws(head_[a])) a++;
    const std::string rest = head_.substr(a);
    constexpr std::string_view kOpen = "<think>";
    if (kOpen.starts_with(rest) && rest.size() < kOpen.size()) return {};  // maybe the start of the tag
    opened_ = true;
    const std::string body = rest.starts_with(kOpen) ? rest.substr(kOpen.size()) : head_;
    head_.clear();
    return inner_.feed(body);
}

std::vector<OutputParser::Event> KolibriParser::finish() {
    std::vector<Event> ev;
    if (!opened_) {
        ev = inner_.feed(head_);
        opened_ = true;
    }
    for (auto& e : inner_.finish()) ev.push_back(std::move(e));
    return ev;
}

std::string KolibriFormat::forced_call(const std::string& name) const {
    return name.empty() ? "<tool_call>\n{\"name\": \"" : "<tool_call>\n{\"name\": \"" + name + "\", \"arguments\": ";
}

std::vector<ChatPiece> KolibriFormat::forced_call_pieces(const std::string& name) const {
    if (name.empty()) return {{"<tool_call>\n{\"name\": \"", false}};
    return {{"<tool_call>\n{\"name\": \"", false}, {name, true}, {"\", \"arguments\": ", false}};
}

void register_chat_kolibri1() {
    static const KolibriFormat fmt;
    register_chat_format(ChatFamily::Kolibri, &fmt);
}

}  // namespace tona::server
