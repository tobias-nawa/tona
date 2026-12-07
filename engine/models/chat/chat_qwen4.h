// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Chat format of the Qwen4 family (ChatML turns, leading "Reasoning effort is set to <effort>." system block,
// compact <think></think> tags, XML tool calls, native <|im_start|>tool turns). Part of chat_format.h; the GGUF's
// tokenizer.chat_template is the reference.
#pragma once

#include "models/chat/chat_format.h"

namespace tona::server {

class Qwen4Format final : public ChatFormat {
public:
    std::vector<ChatPiece> render_pieces(const std::vector<Message>& msgs, const json& tools, bool thinking,
                                         const std::string& effort) const override;
    std::unique_ptr<OutputParser> make_parser(bool thinking, const json& tools) const override;
    std::string_view turn_start() const override { return "<|im_start|>"; }
    std::vector<std::string_view> stop_texts() const override { return {"<|im_end|>"}; }
    std::string_view think_end() const override { return "</think>"; }
    std::string think_close(bool with_message) const override;
    DefaultSampling default_sampling(bool thinking) const override {
        return thinking ? DefaultSampling{1.0f, 0.95f, 20} : DefaultSampling{0.7f, 0.8f, 20};
    }
};

}  // namespace tona::server
