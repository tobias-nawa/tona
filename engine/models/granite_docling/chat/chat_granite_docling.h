// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chat format and OCR prompt template for Granite Docling V2 (chat_template.jinja):
//   <|start_of_role|>user<|end_of_role|><image><doclang><|end_of_text|>\n
//   <|start_of_role|>assistant<|end_of_role|>
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "models/chat/chat_format.h"

namespace tona::server {

// Build the exact Granite Docling V2 OCR prompt string:
//   empty tasks -> "<doclang>"
//   non-empty   -> "<doclang> [<table>, <formula>]" (single space after <doclang>, ", " separator)
std::string format_granite_docling_prompt(const std::vector<std::string>& tasks = {});

class GraniteDoclingFormat final : public ChatFormat {
public:
    std::vector<ChatPiece> render_pieces(const std::vector<Message>& msgs, const json& tools, bool thinking,
                                         const std::string& effort) const override;
    std::unique_ptr<OutputParser> make_parser(bool thinking, const json& tools) const override;
    std::string_view turn_start() const override { return "<|start_of_role|>"; }
    std::vector<std::string_view> stop_texts() const override { return {"<|end_of_text|>"}; }
    std::string_view think_end() const override { return ""; }
    std::string think_close(bool) const override { return ""; }
};

class GraniteDoclingParser final : public OutputParser {
public:
    std::vector<Event> feed(const std::string& piece) override;
    std::vector<Event> finish() override { return {}; }
    bool truncated() const override { return false; }
};

}  // namespace tona::server
