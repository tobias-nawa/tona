// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the server needs from the chat format of a model family: render the conversation, parse the output, and the
// texts of the special tokens the engine looks up in the vocabulary. One implementation per ChatFamily
// (model/arch.h), chosen once at load from ModelBase::chat_family(); shared server code never tests the family itself.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "models/arch.h"
#include "models/chat/chat.h"

namespace tona::server {

// Model-family sampling defaults used when a request omits temperature (overridden by TONA_TEMPERATURE)
struct DefaultSampling {
    float temperature = 0.7f;
    float top_p = 0.9f;
    int top_k = 40;
};

class ChatFormat {
public:
    virtual ~ChatFormat() = default;

    // tools: list in OpenAI format [{"type": "function", "function": {name, description, parameters}}]
    // thinking: on (the template's default; effort is low, medium, high, xhigh or max, as far as the template knows
    // levels) or off
    virtual std::vector<ChatPiece> render_pieces(const std::vector<Message>& msgs, const json& tools, bool thinking,
                                                 const std::string& effort) const = 0;
    // Parser for one answer; it keeps a reference to tools, which must outlive it
    virtual std::unique_ptr<OutputParser> make_parser(bool thinking, const json& tools) const = 0;

    // Token texts of the format (looked up in the vocabulary once, at load)
    virtual std::string_view turn_start() const = 0;  // opens a message; the checkpoint seams sit before it
    // Every token that opens a message of any role (system, user, assistant, tool); the seams of the prompt cache and
    // the warm-up sit before the last of them. Default: turn_start(), which opens every message in the im_start family.
    virtual std::vector<std::string_view> message_openers() const { return {turn_start()}; }
    // The token that opens the answer when the rendered prompt ends with a generation prompt (the answer's opener is
    // the last opener of the prompt); empty when the prompt ends with the last message and the model writes the opener
    virtual std::string_view answer_opener() const { return turn_start(); }
    // What the model's turn starts with when it answers without thinking, after the rendered prompt (thinking off): the
    // text that the model would write first and that the template does not render. Empty when the prompt already ends
    // inside the turn (an im_start family ends with the assistant opener) or the model starts the answer itself
    // (Mistral after [/INST]). Anything that reads the first token of the answer (the option scoring of the memory
    // judge and tona-option-probs) renders the prompt, appends this, and reads there. nullopt: the format cannot say
    // where the answer starts, so nothing reads an answer in it. The test test_answer_start checks it for every format
    // against the way the format renders a finished conversation.
    virtual std::optional<std::string> answer_start() const { return std::string(); }
    // Tokens that close a message before the next opener (<|im_end|> and the newline); the warm-up ends before them
    virtual size_t closing_tokens() const { return 2; }
    virtual std::vector<std::string_view> stop_texts() const = 0;  // end of the model's turn
    virtual std::string_view think_end() const = 0;                // closes the thinking block
    // Text that ends thinking when the budget is reached; with_message: the sentence that asks the model to answer now
    virtual std::string think_close(bool with_message) const = 0;
    // The token with which the model itself opens a thinking block, also when thinking is off in the request (Inkling:
    // the lowest effort level does not switch thinking off); empty: the prompt opens the block or none exists
    virtual std::string_view think_open() const { return {}; }
    // The start of an answer that begins with a tool call, scaffold text after the prompt: name empty means any tool.
    // The default is the Qwen tool-call syntax, which Qwen and Nemotron share.
    virtual std::string forced_call(const std::string& name) const;
    // Piece form of forced_call() for prompt tokenization: delimiters have content = false, name has content = true so
    // client-supplied tool names never expand as special tokens.
    virtual std::vector<ChatPiece> forced_call_pieces(const std::string& name) const;
    // Generation-prompt suffix stripped when the turn becomes history (e.g. Kolibri's empty <think> block with thinking
    // off): the prompt cache saves its restore point right before this suffix so follow-up turns reuse the prefix.
    virtual std::string_view ephemeral_suffix() const { return ""; }
    // Model-family sampling defaults when a request does not pass an explicit temperature.
    virtual DefaultSampling default_sampling(bool thinking) const {
        return thinking ? DefaultSampling{0.8f, 0.95f, 40} : DefaultSampling{0.7f, 0.9f, 40};
    }
};

// Registers a chat format for a ChatFamily; called from generated register_builtin_chat_formats().
void register_chat_format(ChatFamily family, const ChatFormat* format);
void register_builtin_chat_formats();

// The format of a family; throws if the build has none for it yet
const ChatFormat& chat_format(ChatFamily family);

// The pieces of the format concatenated
std::string render_chat(const ChatFormat& fmt, const std::vector<Message>& msgs, const json& tools, bool thinking,
                        const std::string& effort = "xhigh");

}  // namespace tona::server
