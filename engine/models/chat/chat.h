// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Types of the chat layer: messages, rendered pieces and the parser of the model's output. The format of a model family
// (the GGUF's tokenizer.chat_template, reimplemented in C++ instead of running Jinja) is a ChatFormat (chat_format.h);
// tests/chat_vs_jinja.py compares each against its template via jinja2.
#pragma once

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

}  // namespace tona::server
