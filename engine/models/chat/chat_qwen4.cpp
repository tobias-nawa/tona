// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chat template rendering of the Qwen4 family (matching Qwen/Qwen4-35B-A3B tokenizer.chat_template byte-for-byte).
#include "models/chat/chat_qwen4.h"

#include <stdexcept>

#include "models/chat/chat_qwen3.h"
#include "models/chat/chat_util.h"

namespace tona::server {

namespace {

struct PieceBuilder {
    std::vector<ChatPiece> out;
    void put(const std::string& x, bool content, bool allow_images = false) {
        if (x.empty()) return;
        if (out.empty() || out.back().content != content || out.back().allow_images != allow_images)
            out.push_back({std::string(), content, -1, allow_images});
        out.back().text += x;
    }
    void scaffold(const std::string& x) { put(x, false, false); }
    void value(const std::string& x) { put(x, true, false); }
    void content(const std::string& x) { put(x, true, true); }
};

constexpr const char* kToolsIntro =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function "
    "signatures within <tools></tools> XML tags:\n<tools>\n";
constexpr const char* kToolsFormat =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
    "</parameter>\n</function>\n</tool_call>";

// Qwen4 supports xhigh, high, low, and off.
std::string qwen4_effort(bool thinking, const std::string& effort) {
    if (!thinking) return "off";
    if (effort == "low") return "low";
    if (effort == "xhigh" || effort == "max") return "xhigh";
    if (effort.empty() || effort == "high" || effort == "medium") return "high";
    throw std::runtime_error("effort " + effort + ": allowed are xhigh, high, medium, low");
}

void render_preamble(PieceBuilder& b, const std::string& eff, const json& tools) {
    b.scaffold("<|im_start|>system\nReasoning effort is set to " + eff + ".");
    if (tools.is_array() && !tools.empty()) {
        b.scaffold("\n\n");
        b.scaffold(kToolsIntro);
        for (const auto& t : tools) b.value(to_pyjson(t)), b.scaffold("\n");
        b.scaffold(kToolsFormat);
    }
    b.scaffold("<|im_end|>\n");
}

// Emit only structural template tags as scaffold; all client-supplied assistant fields go through value/content so
// special tokens cannot be injected and only Message::content is eligible for image marks.
void render_assistant(PieceBuilder& b, const Message& m) {
    const std::string reasoning = trim(m.reasoning);
    const std::string content = trim(m.content);
    b.scaffold("<|im_start|>assistant\n<think>");
    b.value(reasoning);
    b.scaffold("</think>");
    b.content(content);
    for (const ToolCall& c : m.calls) {
        b.scaffold("<tool_call>\n<function=");
        b.value(c.name);
        b.scaffold(">\n");
        if (c.args.is_object())
            for (auto it = c.args.begin(); it != c.args.end(); ++it) {
                b.scaffold("<parameter=");
                b.value(it.key());
                b.scaffold(">\n");
                b.value(it.value().is_string() ? it.value().get<std::string>() : to_pyjson(it.value()));
                b.scaffold("\n</parameter>\n");
            }
        b.scaffold("</function>\n</tool_call>");
    }
    b.scaffold("<|im_end|>\n");
}

void render_message(PieceBuilder& b, const Message& m) {
    if (m.role == "system" || m.role == "developer") {
        b.scaffold("<|im_start|>system\n"), b.content(m.content), b.scaffold("<|im_end|>\n");
    } else if (m.role == "user") {
        b.scaffold("<|im_start|>user\n"), b.content(m.content), b.scaffold("<|im_end|>\n");
    } else if (m.role == "assistant") {
        render_assistant(b, m);
    } else if (m.role == "tool") {
        b.scaffold("<|im_start|>tool\n"), b.content(m.content), b.scaffold("\n<|im_end|>\n");
    } else {
        throw std::runtime_error("unknown role " + m.role);
    }
}

}  // namespace

std::vector<ChatPiece> Qwen4Format::render_pieces(const std::vector<Message>& msgs, const json& tools, bool thinking,
                                                  const std::string& effort) const {
    if (msgs.empty()) throw std::runtime_error("no messages");
    const std::string eff = qwen4_effort(thinking, effort);
    PieceBuilder b;
    render_preamble(b, eff, tools);
    for (const Message& m : msgs) render_message(b, m);
    b.scaffold("<|im_start|>assistant\n<think>");
    if (!thinking) b.scaffold("</think>");
    return std::move(b.out);
}

std::unique_ptr<OutputParser> Qwen4Format::make_parser(bool thinking, const json& tools) const {
    return std::make_unique<Qwen3CoderParser>(thinking, tools);
}

std::string Qwen4Format::think_close(bool with_message) const {
    return with_message ? "\n\nConsidering the limited time by the user, I have to give the solution based on the "
                          "thinking directly now.</think>"
                        : "</think>";
}

}  // namespace tona::server
