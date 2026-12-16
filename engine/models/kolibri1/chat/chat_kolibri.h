// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chat format of Kolibri 1.1: ChatML turns, a system block that always ends in a "# Reasoning effort" sentence, tools
// as JSON in <tools>, tool calls as {"name": .., "arguments": ..} inside <tool_call>. Thinking is on by default and
// the model opens <think> itself; with thinking off the prompt closes an empty block. Part of chat_format.h; the GGUF's
// own template is the reference (tests/chat_vs_jinja.py, byte-equal).
#pragma once

#include "models/chat/chat_format.h"
#include "models/chat/chat_qwen3.h"

namespace tona::server {

class KolibriFormat final : public ChatFormat {
public:
    std::vector<ChatPiece> render_pieces(const std::vector<Message>& msgs, const json& tools, bool thinking,
                                         const std::string& effort) const override;
    std::unique_ptr<OutputParser> make_parser(bool thinking, const json& tools) const override;
    // Kolibri writes JSON tool calls, so a forced call opens the same way its rendered history does
    std::string forced_call(const std::string& name) const override;
    std::vector<ChatPiece> forced_call_pieces(const std::string& name) const override;
    std::string_view turn_start() const override { return "<|im_start|>"; }
    // 127,906 <|im_end|> and 127,901 <|endoftext|> both end a turn (generation_config.json)
    std::vector<std::string_view> stop_texts() const override { return {"<|im_end|>", "<|endoftext|>"}; }
    std::string_view think_end() const override { return "</think>"; }
    std::string think_close(bool with_message) const override;
    std::string_view ephemeral_suffix() const override { return "<think>\n\n</think>\n\n"; }
};

// Output of Kolibri: with thinking on the answer starts with the model's own <think> (dropped here), then the shared
// Qwen3 parser reads the thinking block, the text and the JSON tool calls
class KolibriParser final : public OutputParser {
public:
    KolibriParser(bool thinking, const json& tools) : inner_(thinking, tools), opened_(!thinking) {}
    std::vector<Event> feed(const std::string& piece) override;
    std::vector<Event> finish() override;
    bool truncated() const override { return inner_.truncated(); }

private:
    Qwen3CoderParser inner_;
    bool opened_;  // the opening <think> was seen or is not expected
    std::string head_;
};

}  // namespace tona::server
