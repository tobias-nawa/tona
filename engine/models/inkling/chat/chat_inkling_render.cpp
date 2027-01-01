// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chat template rendering of the Inkling family: the GGUF's template reimplemented as pieces (byte-equal to the
// template, tests/chat_vs_jinja.py). Quirks kept on purpose: the effort message comes before the first message that is
// no system message (or at the end if there is none), an assistant message with only reasoning or calls writes no empty
// text block, and the arguments of a call are sorted by key while nested objects keep their order.
#include <algorithm>
#include <map>
#include <stdexcept>

#include "models/chat/chat_image_mark.h"
#include "models/chat/chat_segments.h"
#include "models/inkling/chat/chat_inkling.h"

namespace tona::server {

namespace {

constexpr const char* kEnd = "<|end_message|>";

Segments make_segments() {
    return Segments{"<|message_user|>",
                    "<|message_model|>",
                    "<|message_system|>",
                    "<|message_tool|>",
                    "<|content_text|>",
                    "<|content_image|>",
                    "<|content_thinking|>",
                    "<|content_xml|>",
                    "<|content_invoke_tool_json|>",
                    kEnd,
                    "<|content_model_end_sampling|>"};
}

// effort_map of the template, as the text its `{{ num }}` prints
const char* effort_text(const std::string& e) {
    static const std::map<std::string, const char*> table = {{"none", "0"},     {"minimal", "0.1"}, {"low", "0.2"},
                                                             {"medium", "0.7"}, {"high", "0.9"},    {"xhigh", "0.99"},
                                                             {"max", "0.99"}};
    if (e.empty()) return "0.9";  // the template's default
    const auto it = table.find(e);
    if (it == table.end()) throw std::runtime_error("Unknown reasoning_effort: " + e);
    return it->second;
}

const char* role_token(const std::string& role) {
    if (role == "user") return "<|message_user|>";
    if (role == "assistant") return "<|message_model|>";
    if (role == "system") return "<|message_system|>";
    if (role == "tool") return "<|message_tool|>";
    throw std::runtime_error("Unknown message role: " + role);
}

void block(Segments& b, const char* role_tok, const std::string& name, const char* content_token,
           const std::string& text, bool allow_images) {
    b.scaffold(role_tok);
    if (!name.empty()) b.value(name);
    b.scaffold(content_token);
    if (allow_images)
        b.content(text);
    else
        b.value(text);
    b.scaffold(kEnd);
}

void render_tools(Segments& b, const json& tools) {
    if (!tools.is_array() || tools.empty()) return;
    json specs = json::array();
    for (const json& t : tools) {
        const json& fn = t.is_object() && t.contains("function") ? t["function"] : t;
        const auto field = [&](const char* k) { return fn.is_object() && fn.contains(k) ? fn[k] : json(); };
        const auto truthy = [](const json& v) {
            return !(v.is_null() || (v.is_string() && v.get<std::string>().empty()));
        };
        json spec = json::object();
        spec["description"] = truthy(field("description")) ? field("description") : json("");
        spec["name"] = field("name");
        spec["parameters"] = truthy(field("parameters")) ? field("parameters") : json::object();
        spec["type"] = t.is_object() && t.contains("type") && truthy(t["type"]) ? t["type"] : json("function");
        specs.push_back(std::move(spec));
    }
    b.scaffold("<|message_system|>"), b.value("tool_declare"), b.scaffold("<|content_xml|>");
    b.value(to_compact_json(specs, true)), b.scaffold(kEnd);
}

// The template names a tool result after the call it answers (the last call with that id)
std::string tool_name(const std::vector<Message>& msgs, const Message& m) {
    std::string name;
    if (m.call_id.empty()) return name;
    for (const Message& p : msgs)
        if (p.role == "assistant")
            for (const ToolCall& c : p.calls)
                if (c.id == m.call_id) name = c.name;
    return name;
}

void render_call(Segments& b, const ToolCall& c) {
    if (!c.args.is_object()) throw std::runtime_error("tool call arguments must be an object");
    std::string args = "{";
    // dictsort(case_sensitive=true): by key; the value is dumped as it is (nested keys keep their order)
    std::vector<std::string> keys;
    for (auto it = c.args.begin(); it != c.args.end(); ++it) keys.push_back(it.key());
    std::sort(keys.begin(), keys.end());
    for (size_t i = 0; i < keys.size(); i++)
        args += (i ? "," : "") + to_compact_json(json(keys[i]), false) + ":" + to_compact_json(c.args[keys[i]], false);
    args += '}';
    b.scaffold("<|message_model|>"), b.value(c.name), b.scaffold("<|content_invoke_tool_json|>");
    b.value("{\"name\":" + to_compact_json(json(c.name), true) + ",\"args\":" + args + "}"), b.scaffold(kEnd);
}

void render_content_blocks(Segments& b, const char* role_tok, const std::string& name, const std::string& content,
                           bool split_images) {
    if (!split_images || !has_image_mark(content)) {
        block(b, role_tok, name, "<|content_text|>", content, true);
        return;
    }
    // Upstream Inkling-2-Mini template emits each text and image part as its own message block.
    for (const ImageMarkPart& part : split_image_mark_parts(content)) {
        block(b, role_tok, name, part.is_image ? "<|content_image|>" : "<|content_text|>", part.text, true);
    }
}

void render_message(Segments& b, const std::vector<Message>& msgs, const Message& m) {
    const char* role_tok = role_token(m.role);
    const std::string name = m.role == "tool" ? tool_name(msgs, m) : std::string();
    const bool assistant = m.role == "assistant";
    const bool split_images = m.role == "user" || m.role == "tool";
    if (assistant && !m.reasoning.empty()) block(b, role_tok, name, "<|content_thinking|>", m.reasoning, false);
    if (!m.content.empty() || !(assistant && (!m.calls.empty() || !m.reasoning.empty())))
        render_content_blocks(b, role_tok, name, m.content, split_images);
    if (assistant) {
        for (const ToolCall& c : m.calls) render_call(b, c);
        b.scaffold("<|content_model_end_sampling|>");
    }
}

}  // namespace

std::vector<ChatPiece> InklingFormat::render_pieces(const std::vector<Message>& msgs, const json& tools, bool thinking,
                                                    const std::string& effort) const {
    if (msgs.empty()) throw std::runtime_error("no messages");
    const std::string level = effort_text(thinking ? effort : "none");
    const std::string effort_message =
        std::string("<|message_system|><|content_text|>Thinking effort level: ") + level + kEnd;
    Segments b = make_segments();
    render_tools(b, tools);
    bool emitted = false;
    for (const Message& m : msgs) {
        role_token(m.role);  // unknown role: refuse before anything is written for it
        if (!emitted && m.role != "system") b.scaffold(effort_message), emitted = true;
        render_message(b, msgs, m);
    }
    if (!emitted) b.scaffold(effort_message);
    return b.pieces();
}

std::unique_ptr<OutputParser> InklingFormat::make_parser(bool, const json& tools) const {
    return gate_tool_calls(make_inkling_parser(), tools);
}

// The model ends a thinking block with <|end_message|>; no trained sentence that asks it to answer now exists
std::string InklingFormat::think_close(bool) const { return kEnd; }

std::string InklingFormat::forced_call(const std::string& name) const {
    return name.empty() ? "<|message_model|>" : "<|message_model|>" + name + "<|content_invoke_tool_json|>";
}

std::vector<ChatPiece> InklingFormat::forced_call_pieces(const std::string& name) const {
    if (name.empty()) return {{"<|message_model|>", false}};
    return {{"<|message_model|>", false}, {name, true}, {"<|content_invoke_tool_json|>", false}};
}

void register_chat_inkling() {
    static const InklingFormat fmt;
    register_chat_format(ChatFamily::Inkling, &fmt);
}

}  // namespace tona::server
