// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Helpers shared by the Anthropic and OpenAI request parsers
#pragma once

#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

#include "server/api.h"

namespace tona::server {

// Optional field: missing or null gives the default (some proxies send null instead of omitting the field).
// Numbers outside the range of T are clamped, because the conversion would be undefined otherwise (found with
// scripts/fuzz.sh: "max_tokens": 1e91).
template <class T>
T opt(const json& j, const char* key, T def) {
    const auto it = j.find(key);
    if (it == j.end() || it->is_null()) return def;
    if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
        if (it->is_number()) {
            const double v = it->template get<double>();
            if (std::isnan(v)) throw std::invalid_argument(std::string(key) + ": not a number");
            const double lo = (double)std::numeric_limits<T>::lowest(), hi = (double)std::numeric_limits<T>::max();
            if (v <= lo) return std::numeric_limits<T>::lowest();
            if (v >= hi) return std::numeric_limits<T>::max();
            if constexpr (std::is_integral_v<T>)
                if (it->is_number_integer()) return it->template get<T>();  // whole and in range: skip the double
            return (T)v;
        }
    }
    return it->template get<T>();
}

// Decodes the image of one content block (OpenAI image_url, Anthropic image) into the sink and returns its mark.
// Throws std::invalid_argument with a message for the client (URL images, WebP, too many images, bad data).
std::string add_image(ImageSink& sink, const json& block);

// Escapes literal U+001F bytes as "\x1f\x1f" so client text never collides with image_mark(i) ("\x1f<digits>\x1f").
std::string escape_image_marks(std::string_view s);
// Collapses escaped "\x1f\x1f" pairs back to literal U+001F bytes.
std::string unescape_image_marks(std::string_view s);
// Unescapes "\x1f\x1f" -> "\x1f" and replaces each active in-band image_mark(i) once with `replacement`.
std::string strip_image_marks(std::string_view raw, std::vector<bool>& used, std::string_view replacement);

// Validates that role is a canonical chat role (system, user, assistant, tool); throws std::invalid_argument otherwise
// so arbitrary client role strings never reach ChatFormat::render_pieces().
void validate_role(std::string_view role);

// Adds a system message of the history: before the first other message a system message, later appended to the user or
// tool message before it (see api.cpp)
void add_system_message(std::vector<Message>& msgs, std::string text);

// Applies the final request rules: assistant prefill, tool_choice none/any/required/named tool
void finish_request(Request& q, const std::string& choice, const std::string& name);

// max_tokens 0 makes the request a warm-up as in the Anthropic API (empty answer, full usage); it needs a prompt
// without forced start, and no stream. A negative value is an error. Call after finish_request.
void check_max_tokens(Request& q);

// Appends one stop sequence or an array of them to q.stops. Throws std::invalid_argument (a 400) for a non-string
// entry, more than 16 entries, or an entry over 256 bytes: every stop is searched on every generated token.
void add_stops(Request& q, const json& value, const char* field);

// A JSON schema the answer must follow (OpenAI response_format json_schema, Anthropic output_config.format): compiled
// at parse time, so an invalid or unsupported schema is a 400 with the reason. The generator masks the tokens of the
// answer.
void set_response_schema(Request& q, const json& schema, const std::string& name);
// A schema cannot combine with a forced tool call, and an assistant prefill must fit it (400)
void check_response_format_compat(const Request& q);
// Anthropic output_config.format (and the older output_format): {"type": "json_schema", "schema": {...}}
void read_output_format(Request& q, const json& r);

// Sampling fields shared by both APIs: temperature, top_p, top_k, seed, stream and the extensions min_p,
// presence_penalty, frequency_penalty, repetition_penalty (also repeat_penalty) and logit_bias. A value out of range or
// of the wrong type throws std::invalid_argument (HTTP 400) with the field name.
void read_sampling(Request& q, const json& r);

// Fields that would change the meaning of the request and are not supported (n above 1, best_of, logprobs, the legacy
// functions, ...) throw std::invalid_argument. api: "openai" or "anthropic".
void reject_unsupported_fields(const json& r, bool openai);

// The top-level body fields the server reads, per API
const std::set<std::string>& read_fields(bool openai);

// Names the top-level fields (and chat_template_kwargs keys) that the server accepts without acting on them
std::vector<std::string> ignored_fields_of(const json& r, bool openai);

}  // namespace tona::server
