// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Requests of the Anthropic and OpenAI APIs -> messages in the chat template's format (server/chat)
#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "media/image/image_decode.h"
#include "models/chat/chat_format.h"

namespace tona::server {

namespace schema {
struct CompiledSchema;
}

enum class ResponseFormatKind { text, json_object, json_schema };

// Image of a request: decoded pixels (shared, a Request is copied) and the token budget the client asked for
struct ImagePart {
    std::shared_ptr<const vision::Image> img;
    int max_tokens = 0;  // 0: the server default; OpenAI detail "low" and "high" set the budget (see api_image.cpp)
};

// No max_tokens in the request: up to the end of the context as with OpenAI. Lookback treats it as "reserve nothing"
// (context::kMaxTokensUnset, same value; test_context_hook checks it).
inline constexpr int kMaxTokensUnset = std::numeric_limits<int>::max();

struct Request {
    // 8-byte aligned fields first to avoid excessive padding (clang-analyzer-optin.performance.Padding)
    uint64_t seed = 0;  // 0: random
    // Lookback: index in msgs of the first message the next mask batch would change (0: none); the prompt cache keeps
    // a checkpoint just before it (Generator::plan_checkpoints)
    size_t ckpt_msg = 0;
    json tools = json::array();
    // OpenAI response_format (text, json_object, json_schema): compiled at parse time so invalid schemas return 400
    std::shared_ptr<const schema::CompiledSchema> response_schema;
    std::vector<Message> msgs;
    // Images in the order they appear; a message's content refers to image i by the mark image_mark(i)
    std::vector<ImagePart> images;
    std::vector<std::string> stops;
    // logit_bias of the request: (token id, bias); the ids are checked against the vocabulary by check_logit_bias
    std::vector<std::pair<int32_t, float>> logit_bias;
    std::string model;  // requested model id (empty or "default" -> active default slot in ModelPool)
    // Effort as in Anthropic: low, medium, high, xhigh, max (OpenAI: reasoning_effort). It acts through the line in
    // the template (chat_qwen3_render.cpp) and the thinking budget per level (tona-server, TONA_THINK_BUDGET)
    std::string effort = "high";
    // Start of the answer that is already given: forced from tool_choice (scaffold, "<tool_call>\n<function=..."),
    // prefill from a last assistant message (content). The answer contains neither; the parser is told (prime).
    std::string forced, prefill;
    std::string force_name;
    std::string response_schema_name;
    // 4-byte fields
    int think_budget = -1;              // explicit: thinking {type: enabled, budget_tokens} (-1: from the effort level)
    int max_tokens = 4096;              // kMaxTokensUnset: no limit given
    float temperature = -1, top_p = 1;  // -1: not given (server default TONA_TEMPERATURE)
    int top_k = 0;
    float min_p = 0;                                    // 0: off
    float presence_penalty = 0, frequency_penalty = 0;  // 0: off, OpenAI range -2 to 2
    float repetition_penalty = 1;                       // 1: off, vLLM and llama.cpp range (0, 2]
    int logprobs = -1;  // -1: off; else the number of alternatives (top_logprobs, 0 to 20)
    ResponseFormatKind response_format = ResponseFormatKind::text;
    // 1-byte fields
    bool thinking = false;
    // max_tokens 0: warm-up. Compute the prompt and store its checkpoints, sample nothing (set by check_max_tokens)
    bool warm = false;
    bool stream = false;
    // forced came from tool_choice (name empty: any tool): the text is the format's (forced_text), forced holds the
    // default text
    bool force_tool = false;
    bool response_schema_strict = false;
};

// Prompt of the request in pieces: chat template, then forced and prefill
std::vector<ChatPiece> request_pieces(const ChatFormat& fmt, const Request& q);
// Feed the given start to the parser (its events are not part of the answer)
// The text of the forced start: the format's call syntax for a tool_choice, else q.forced (fmt null: q.forced)
std::string forced_text(const ChatFormat* fmt, const Request& q);
void prime(OutputParser& p, const Request& q, const ChatFormat* fmt = nullptr);

// Rejects a logit_bias id that is not a token of the model (HTTP 400); call once the tokenizer is known
void check_logit_bias(const Request& q, int32_t n_vocab);

// Maximum images permitted in a single request (enforced at parse time and during prompt encoding).
inline constexpr size_t kMaxRequestImages = 10;

// Where the images of a content field go. Without a sink an image block becomes the text "[image omitted]".
struct ImageSink {
    explicit ImageSink(std::vector<ImagePart>* images) : out(images) {}
    std::vector<ImagePart>* out;
    vision::DecodeLimits limits;
    size_t max_images = kMaxRequestImages;
    int64_t max_total_pixels = 80'000'000;  // all images of the request, before the resize
};
// A mark in message content for image i: U+001F, the index, U+001F. Only request_pieces gives it a meaning, and only
// for a request that has images. Literal U+001F bytes in user/assistant/tool text are escaped as "\x1f\x1f" while
// images are present so client text can never forge an image mark.
std::string image_mark(size_t i);

// Text of a content field: string or list of blocks ({type: text, text}). Image blocks become marks (see ImageSink) or,
// without a sink, are omitted. A block that is not a valid image throws std::invalid_argument (HTTP 400).
std::string text_of(const json& c, ImageSink* sink = nullptr);
// Merge consecutive user messages into one
void merge_users(std::vector<Message>& msgs);
// Effort level of a request value; unknown values give "high"
std::string effort_level(const std::string& e);
// think_default: whether to think when the request does not say
Request from_anthropic(const json& r, bool think_default);
Request from_openai(const json& r, bool think_default);

}  // namespace tona::server
