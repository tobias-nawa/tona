// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chat template rendering of the Nemotron family: the GGUF's template reimplemented as pieces. Every deviation from the
// template is a bug (tests/chat_vs_jinja.py compares byte for byte), so the quirks are kept on purpose: the system
// block is always written, content is never trimmed (except where the template trims), a tool message at the very
// start opens no user turn, and values render as Python would print them (True, None, repr of lists).
#include <algorithm>
#include <stdexcept>
#include <string_view>

#include "models/chat/chat_image_mark.h"
#include "models/chat/chat_qwen3.h"
#include "models/chat/chat_segments.h"
#include "models/chat/chat_util.h"
#include "models/nemotron_h/chat/chat_nemotron.h"

namespace tona::server {

namespace {

// The special tokens the scaffold writes (see chat_segments.h)
Segments make_segments() {
    return Segments{"<|im_start|>", "<|im_end|>",   "<think>",         "</think>",
                    "<tool_call>",  "</tool_call>", "<tool_response>", "</tool_response>"};
}

// Python repr of a string: single quotes unless the text has a ' and no "
std::string py_quote(const std::string& s) {
    const char q = s.contains('\'') && !s.contains('"') ? '"' : '\'';
    std::string o(1, q);
    for (const unsigned char c : s) {
        if (c == '\\' || c == (unsigned char)q) {
            o += '\\', o += (char)c;
        } else if (c == '\n') {
            o += "\\n";
        } else if (c == '\r') {
            o += "\\r";
        } else if (c == '\t') {
            o += "\\t";
        } else if (c < 0x20 || c == 0x7f) {
            static const char* hex = "0123456789abcdef";
            o += "\\x", o += hex[c >> 4], o += hex[c & 15];
        } else {
            o += (char)c;
        }
    }
    return o + q;
}

// Python repr of a JSON value (what str() prints for a list, a dict or inside them)
std::string py_repr(const json& j) {
    if (j.is_null()) return "None";
    if (j.is_boolean()) return j.get<bool>() ? "True" : "False";
    if (j.is_string()) return py_quote(j.get<std::string>());
    if (j.is_array()) {
        std::string o = "[";
        for (size_t i = 0; i < j.size(); i++) o += (i ? ", " : "") + py_repr(j[i]);
        return o + "]";
    }
    if (j.is_object()) {
        std::string o = "{";
        for (auto it = j.begin(); it != j.end(); ++it)
            o += std::string(o.size() > 1 ? ", " : "") + py_quote(it.key()) + ": " + py_repr(it.value());
        return o + "}";
    }
    return j.dump();
}

// Jinja's `string` filter
std::string py_str(const json& j) { return j.is_string() ? j.get<std::string>() : py_repr(j); }

// `x | tojson if x is mapping or (x is sequence and x is not string) else x | string`
std::string json_or_str(const json& j) { return j.is_object() || j.is_array() ? to_pyjson(j) : py_str(j); }

// The macro render_extra_keys: every key of a mapping that is not handled, as its own tag
void extra_keys(Segments& b, const json& dict, std::initializer_list<const char*> handled) {
    if (!dict.is_object()) return;
    for (auto it = dict.begin(); it != dict.end(); ++it) {
        if (std::any_of(handled.begin(), handled.end(), [&](const char* h) { return it.key() == h; })) continue;
        b.scaffold("\n<"), b.value(it.key()), b.scaffold(">");
        b.value(json_or_str(it.value()));
        b.scaffold("</"), b.value(it.key()), b.scaffold(">");
    }
}

// Text of a field that the template prints as `field | trim` / `field | string`
void tagged(Segments& b, const char* tag, const std::string& text) {
    b.scaffold(std::string("\n<") + tag + ">"), b.value(text), b.scaffold(std::string("</") + tag + ">");
}

void render_parameters(Segments& b, const json& params) {
    const bool props = params.is_object() && params.contains("properties") && params["properties"].is_object();
    b.scaffold("\n<parameters>");
    if (props) {
        for (auto it = params["properties"].begin(); it != params["properties"].end(); ++it) {
            const json& f = it.value();
            b.scaffold("\n<parameter>");
            tagged(b, "name", it.key());
            if (f.is_object() && f.contains("type")) tagged(b, "type", py_str(f["type"]));
            if (f.is_object() && f.contains("description")) tagged(b, "description", trim(py_str(f["description"])));
            if (f.is_object() && f.contains("enum")) tagged(b, "enum", to_pyjson(f["enum"]));
            extra_keys(b, f, {"name", "type", "description", "enum"});
            b.scaffold("\n</parameter>");
        }
    }
    extra_keys(b, params, {"type", "properties", "required"});
    if (params.is_object() && params.contains("required")) tagged(b, "required", to_pyjson(params["required"]));
    b.scaffold("\n</parameters>");
}

void render_tool(Segments& b, const json& entry) {
    const json& tool = entry.is_object() && entry.contains("function") ? entry["function"] : entry;
    b.scaffold("\n<function>");
    tagged(b, "name", tool.is_object() && tool.contains("name") ? py_str(tool["name"]) : "");
    if (tool.is_object() && tool.contains("description")) tagged(b, "description", trim(py_str(tool["description"])));
    render_parameters(b, tool.is_object() && tool.contains("parameters") ? tool["parameters"] : json());
    extra_keys(b, tool, {"type", "name", "description", "parameters"});
    b.scaffold("\n</function>");
}

constexpr const char* kToolsFormat =
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple "
    "lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow "
    "the specified format: an inner <function=...></function> block must be nested within "
    "<tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional "
    "reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If "
    "there is no function call available, answer the question like normal with your current knowledge and "
    "do not tell the user about function calls\n</IMPORTANT>";

void render_system(Segments& b, const std::string& system, const json& tools) {
    b.scaffold("<|im_start|>system\n"), b.content(system);
    if (tools.is_array() && !tools.empty()) {
        if (!system.empty()) b.scaffold("\n\n");
        b.scaffold("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (const json& t : tools) render_tool(b, t);
        b.scaffold(kToolsFormat);
    }
    b.scaffold("<|im_end|>\n");
}

// Text after the last </think>, before the first <think>
std::string after_last(const std::string& s, const std::string& tag) {
    const size_t p = s.rfind(tag);
    return p == std::string::npos ? s : s.substr(p + tag.size());
}

bool has(const std::string& s, const char* what) { return s.contains(what); }

std::string rtrim(const std::string& s) {
    size_t b = s.size();
    while (b > 0 && is_ws(s[b - 1])) b--;
    return s.substr(0, b);
}

// Split embedded <think>...</think> into scaffold delimiters + content body so untrusted text never enters scaffold.
void emit_embedded_think(Segments& b, const std::string& text) {
    constexpr std::string_view kOpen = "<think>";
    constexpr std::string_view kClose = "</think>";
    const size_t open = text.find(kOpen);
    const size_t close = text.rfind(kClose);
    if (open != std::string::npos && close != std::string::npos && open < close) {
        b.content(text.substr(0, open));
        b.scaffold(std::string(kOpen));
        b.content(text.substr(open + kOpen.size(), close - (open + kOpen.size())));
        b.scaffold(std::string(kClose));
        b.content(text.substr(close + kClose.size()));
        return;
    }
    b.content(text);
}

// The history before the last user message keeps no reasoning (truncate_history_thinking, on by default).
void render_assistant_content(Segments& b, const Message& m, bool truncated) {
    const bool has_reasoning = !trim(m.reasoning).empty();
    const bool has_open = has(m.content, "<think>");
    const bool has_close = has(m.content, "</think>");
    if (!truncated) {
        if (has_reasoning) {
            b.scaffold("<think>\n"), b.value(m.reasoning), b.scaffold("</think>"), b.content(rtrim(m.content));
        } else if (!has_open && !has_close) {
            b.scaffold("<think></think>"), b.content(rtrim(m.content));
        } else {
            emit_embedded_think(b, trim(m.content));
        }
        return;
    }
    if (m.calls.empty()) {
        if (!has_reasoning && has_open != has_close) {
            b.content(trim(m.content));
            return;
        }
        b.scaffold("<think></think>"), b.content(rtrim(after_last(m.content, "</think>")));
        return;
    }
    b.scaffold("<think></think>");
    if (!has_reasoning && !has_close && has_open)
        b.content(m.content.substr(0, m.content.find("<think>")));
    else
        b.content(after_last(m.content, "</think>"));
}

void render_calls(Segments& b, const std::vector<ToolCall>& calls) {
    for (const ToolCall& c : calls) {
        b.scaffold("<tool_call>\n<function="), b.value(c.name), b.scaffold(">\n");
        if (c.args.is_object())
            for (auto it = c.args.begin(); it != c.args.end(); ++it) {
                b.scaffold("<parameter="), b.value(it.key()), b.scaffold(">\n");
                b.value(json_or_str(it.value())), b.scaffold("\n</parameter>\n");
            }
        b.scaffold("</function>\n</tool_call>\n");
    }
}

// Emit structural delimiters as scaffold and client-supplied assistant fields as value so history cannot inject
// special tokens or bypass image-mark stripping.
void render_assistant(Segments& b, const Message& m, bool truncated) {
    b.scaffold("<|im_start|>assistant\n");
    render_assistant_content(b, m, truncated);
    if (!m.calls.empty()) {
        b.scaffold("\n");
        render_calls(b, m.calls);
    }
    b.scaffold("<|im_end|>\n");
}

struct Turn {
    const std::vector<Message>& msgs;
    int64_t last_user;  // index of the last user message, -1 if there is none
    bool medium;
};

// Upstream Nemotron VL template numbers images ("<image 1>", "<image 2>", ...) only when a user message carries >1.
std::string format_user_images(const std::string& content) {
    if (count_image_marks(content) <= 1) return content;
    std::string out;
    size_t img_num = 0;
    for (const ImageMarkPart& part : split_image_mark_parts(content)) {
        if (part.is_image) out += "<image " + std::to_string(++img_num) + ">";
        out += part.text;
    }
    return out;
}

void render_message(Segments& b, const Turn& t, size_t i) {
    const Message& m = t.msgs[i];
    const int64_t at = (int64_t)i;
    if (m.role == "assistant") {
        render_assistant(b, m, at < t.last_user);
    } else if (m.role == "tool") {
        if (i > 0 && t.msgs[i - 1].role != "tool") b.scaffold("<|im_start|>user\n");
        b.scaffold("<tool_response>\n"), b.content(m.content), b.scaffold("\n</tool_response>\n");
        if (i + 1 == t.msgs.size() || t.msgs[i + 1].role != "tool") b.scaffold("<|im_end|>\n");
    } else {
        const std::string body = m.role == "user" ? format_user_images(m.content) : m.content;
        b.scaffold("<|im_start|>"), b.content(m.role + "\n" + body);
        if (m.role == "user" && at == t.last_user && t.medium) b.scaffold("\n\n{reasoning effort: efficient}");
        b.scaffold("<|im_end|>\n");
    }
}

}  // namespace

std::vector<ChatPiece> NemotronFormat::render_pieces(const std::vector<Message>& msgs, const json& tools, bool thinking,
                                                     const std::string& effort) const {
    if (msgs.empty()) throw std::runtime_error("no messages");
    const bool has_system = msgs[0].role == "system";
    const std::vector<Message> loop(msgs.begin() + (has_system ? 1 : 0), msgs.end());
    // The template knows one reduced level (medium_effort); low is the nearest to it
    const bool medium = effort == "medium" || effort == "low";
    if (!medium && !effort.empty() && effort != "xhigh" && effort != "high" && effort != "max")
        throw std::runtime_error("effort " + effort + ": allowed are xhigh, medium, low");
    int64_t last_user = -1;
    for (size_t i = 0; i < loop.size(); i++)
        if (loop[i].role == "user") last_user = (int64_t)i;

    Segments b = make_segments();
    render_system(b, has_system ? msgs[0].content : std::string(), tools);
    const Turn turn{loop, last_user, medium};
    for (size_t i = 0; i < loop.size(); i++) render_message(b, turn, i);
    b.scaffold(thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think></think>");
    return b.pieces();
}

std::unique_ptr<OutputParser> NemotronFormat::make_parser(bool thinking, const json& tools) const {
    return std::make_unique<Qwen3CoderParser>(thinking, tools);
}

std::string NemotronFormat::think_close(bool) const { return "</think>"; }

void register_chat_nemotron_h() {
    static const NemotronFormat fmt;
    register_chat_format(ChatFamily::Nemotron, &fmt);
}

}  // namespace tona::server
