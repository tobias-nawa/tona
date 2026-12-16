// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Types of the chat layer: messages, rendered pieces and the parser of the model's output. The format of a model family
// (the GGUF's tokenizer.chat_template, reimplemented in C++ instead of running Jinja) is a ChatFormat (chat_format.h);
// tests/chat_vs_jinja.py compares each against its template via jinja2.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "third_party/nlohmann/json.hpp"

namespace tona::server {

using json = nlohmann::ordered_json;

struct ToolCall {
    std::string id, name;
    json args = json::object();
    // Tool arguments are an object in both APIs; a model that wrote an array, number, null or string gets {}
    json object_args() const { return args.is_object() ? args : json::object(); }
};

struct Message {
    std::string role;  // system, user, assistant, tool
    std::string content;
    std::string reasoning;  // assistant only
    std::vector<ToolCall> calls;
    std::string call_id =
        "";  // tool only: the id of the call this message answers (formats that name the result's tool)
};

// Piece of the rendered chat: template scaffold (special tokens apply) or foreign content (system prompt, user text,
// tool results, tool descriptions). Content is encoded without special tokens so that a "<|im_end|>" in a file the
// model read does not end a role. The pieces concatenated are render_chat.
struct ChatPiece {
    std::string text;
    bool content;
    // >= 0: this piece is image number `image` of the request (text is empty); set by request_pieces for the marks in
    // the content, never by a chat format
    int image = -1;
    // true: came from Message::content where request parsers insert image_mark(i) and escape literal U+001F bytes as
    // "\x1f\x1f". False for scaffold, tools, tool calls, and reasoning so literal U+001F bytes there never hijack
    // image marks or get collapsed.
    bool allow_images = false;
};
// json like Jinja's tojson (Python json.dumps: ", " and ": ", non-ASCII unchanged)
std::string to_pyjson(const json& j);
// json.dumps(separators=(",", ":"), sort_keys=sort_keys), non-ASCII unchanged
std::string to_compact_json(const json& j, bool sort_keys);

// Splits the model output piece by piece into thinking, text and tool calls. Parts of tags and trailing whitespace
// are held back until it is clear where they belong. One implementation per chat family (chat_format.h).
class OutputParser {
public:
    struct Event {
        enum Kind { thinking, text, tool_call } kind;
        std::string delta;
        ToolCall call;
    };
    virtual ~OutputParser() = default;
    virtual std::vector<Event> feed(const std::string& piece) = 0;
    virtual std::vector<Event> finish() = 0;
    virtual bool truncated() const = 0;  // after finish: a truncated tool call was dropped
};

// Parser for a request that offered no tools (none given, or tool_choice none): a format whose own parser does not
// check this gets wrapped, and every call it finds comes out as plain text. A client that turned tools off must never
// receive a structured call, which its agent loop could run.
class NoToolCallsParser final : public OutputParser {
public:
    explicit NoToolCallsParser(std::unique_ptr<OutputParser> inner) : inner_(std::move(inner)) {}
    std::vector<Event> feed(const std::string& piece) override { return as_text(inner_->feed(piece)); }
    std::vector<Event> finish() override { return as_text(inner_->finish()); }
    bool truncated() const override { return inner_->truncated(); }

private:
    static std::vector<Event> as_text(std::vector<Event> ev) {
        for (Event& e : ev) {
            if (e.kind != Event::tool_call) continue;
            e = {Event::text,
                 e.call.name + " " + e.call.object_args().dump(-1, ' ', false, json::error_handler_t::replace),
                 {}};
        }
        return ev;
    }
    std::unique_ptr<OutputParser> inner_;
};

inline std::unique_ptr<OutputParser> gate_tool_calls(std::unique_ptr<OutputParser> p, const json& tools) {
    if (tools.is_array() && !tools.empty()) return p;
    return std::make_unique<NoToolCallsParser>(std::move(p));
}

}  // namespace tona::server
