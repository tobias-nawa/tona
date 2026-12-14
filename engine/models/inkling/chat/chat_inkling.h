// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chat format of the Inkling family (Inkling-2-Mini): a turn is a list of blocks, each opened by a role token and a
// content token and closed by <|end_message|>. The thinking effort is a number in a system message, tools are one JSON
// block, a call is JSON with the name and the arguments. Part of chat_format.h; the GGUF's own template is the
// reference (tests/chat_vs_jinja.py, byte-equal). The template ends without a generation prompt: the model writes its
// own
// <|message_model|>.
#pragma once

#include "models/chat/chat_format.h"

namespace tona::server {

class InklingFormat final : public ChatFormat {
public:
    // thinking off: effort level 0 (the minimum, which does not switch thinking off completely, model card);
    // otherwise low, medium, high, xhigh, max (and none, minimal) as the template's effort_map
    std::vector<ChatPiece> render_pieces(const std::vector<Message>& msgs, const json& tools, bool thinking,
                                         const std::string& effort) const override;
    std::unique_ptr<OutputParser> make_parser(bool thinking, const json& tools) const override;
    std::string_view turn_start() const override { return "<|message_user|>"; }
    std::vector<std::string_view> stop_texts() const override { return {"<|content_model_end_sampling|>"}; }
    // A thinking block ends like every block: the model goes on with a text block of its own
    std::string_view think_end() const override { return "<|end_message|>"; }
    std::string think_close(bool with_message) const override;
    // A call is  <|message_model|> NAME <|content_invoke_tool_json|>  and the JSON; without a name the model chooses it
    std::string forced_call(const std::string& name) const override;
    std::vector<ChatPiece> forced_call_pieces(const std::string& name) const override;
};

// Output of the Inkling family: thinking, text and tool-call blocks (see chat_inkling_parser.cpp)
std::unique_ptr<OutputParser> make_inkling_parser();

}  // namespace tona::server
