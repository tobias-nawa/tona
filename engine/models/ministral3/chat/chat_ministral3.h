// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chat format of Ministral 3 (mistral3): <s>, [SYSTEM_PROMPT]...[/SYSTEM_PROMPT],
// [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS], [INST]...[/INST], assistant text + [TOOL_CALLS]name[ARGS]{...} + </s>,
// [TOOL_RESULTS]...[/TOOL_RESULTS].
#pragma once

#include "models/chat/chat_format.h"

namespace tona::server {

class Mistral3Format final : public ChatFormat {
public:
    std::vector<ChatPiece> render_pieces(const std::vector<Message>& msgs, const json& tools, bool thinking,
                                         const std::string& effort) const override;
    std::unique_ptr<OutputParser> make_parser(bool thinking, const json& tools) const override;
    std::string_view turn_start() const override { return "[INST]"; }
    // User turns, tool results and the system prompt open with a tag; an answer has none and the prompt ends with the
    // closing tag of the last message
    std::vector<std::string_view> message_openers() const override {
        return {"[SYSTEM_PROMPT]", "[INST]", "[TOOL_RESULTS]"};
    }
    std::string_view answer_opener() const override { return ""; }
    size_t closing_tokens() const override { return 0; }
    std::vector<std::string_view> stop_texts() const override { return {"</s>"}; }
    std::string_view think_end() const override { return "[/THINK]"; }
    std::string think_close(bool with_message) const override;
    std::string forced_call(const std::string& name) const override;
    std::vector<ChatPiece> forced_call_pieces(const std::string& name) const override;
    // Mistral instruct models recommend low temperature (0.15) without top_k truncation
    DefaultSampling default_sampling(bool) const override { return {0.15f, 1.0f, 0}; }
};

class Mistral3Parser final : public OutputParser {
public:
    // tools: the offered tools; a call inside an unclosed [THINK] block counts only for one of them
    explicit Mistral3Parser(json tools = json::array()) : tools_(std::move(tools)) {}
    std::vector<Event> feed(const std::string& piece) override;
    std::vector<Event> finish() override;
    bool truncated() const override { return truncated_; }

private:
    bool offers(const std::string& name) const;
    void emit_text(std::vector<Event>& out, std::string s) const;
    size_t partial_tag_len() const;
    std::string buf_;
    bool in_think_ = false;  // inside [THINK]...[/THINK]: text is reasoning
    json tools_;
    bool in_tools_ = false;
    // [TOOL_CALLS] came inside an open [THINK] block: it is text unless a complete call to an offered tool ends the
    // output
    bool held_in_think_ = false;
    bool truncated_ = false;
};

}  // namespace tona::server
