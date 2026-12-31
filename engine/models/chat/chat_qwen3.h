// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chat format of the Qwen3 family (Coder, and Ornith: ChatML turns, <think>, XML tool calls). Part of chat_format.h.
#pragma once

#include <optional>

#include "models/chat/chat_format.h"

namespace tona::server {

class Qwen3CoderFormat final : public ChatFormat {
public:
    // effort_lines: the template puts "Reasoning effort is set to ..." into the system message when thinking is on
    explicit Qwen3CoderFormat(bool effort_lines = true) : effort_lines_(effort_lines) {}
    std::vector<ChatPiece> render_pieces(const std::vector<Message>& msgs, const json& tools, bool thinking,
                                         const std::string& effort) const override;
    std::unique_ptr<OutputParser> make_parser(bool thinking, const json& tools) const override;
    std::string_view turn_start() const override { return "<|im_start|>"; }
    std::vector<std::string_view> stop_texts() const override { return {"<|im_end|>", "<|endoftext|>"}; }
    std::string_view think_end() const override { return "</think>"; }
    std::string think_close(bool with_message) const override;
    // Qwen recommendation (research/measurements/2026-10-26-effort.md): T 1.0 / top_p 0.95 / top_k 20 with thinking
    DefaultSampling default_sampling(bool thinking) const override {
        return thinking ? DefaultSampling{1.0f, 0.95f, 20} : DefaultSampling{0.7f, 0.8f, 20};
    }

private:
    bool effort_lines_;
};

// Output of the Qwen3 family: <think> block, text, <tool_call> blocks in the XML form (and the older JSON form)
class Qwen3CoderParser final : public OutputParser {
public:
    Qwen3CoderParser(bool thinking, const json& tools);
    std::vector<Event> feed(const std::string& piece) override;
    std::vector<Event> finish() override;
    bool truncated() const override { return truncated_; }

private:
    // think_call: a <tool_call> showed up inside thinking; buf_ holds it (with the whitespace before it) until it is
    // clear whether it is a call at the end of the output or only text of the thinking
    enum State { think, text, call, think_call } st_;
    enum class Verdict { need_more, call, thinking };
    bool at_start_ = true;  // drop whitespace at the start of a section
    bool truncated_ = false;
    std::string buf_;
    json tools_;  // owned: callers pass temporaries
    bool tools_offered_;
    std::string section_tag() const;
    void flush_text(std::vector<Event>& ev, bool all);
    void pump(std::vector<Event>& ev, bool final);
    bool step_think(std::vector<Event>& ev);
    bool step_think_call(std::vector<Event>& ev, bool final);
    std::optional<Verdict> split_think_call(bool final, std::string& body, std::string& after) const;
    Verdict judge_think_call(bool final, ToolCall& call) const;
    size_t partial_tag_len() const;
    bool offers(const std::string& name) const;
    ToolCall parse_call(const std::string& body) const;
};

}  // namespace tona::server
