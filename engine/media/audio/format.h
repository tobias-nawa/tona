// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Output formatters for OpenAI /v1/audio/transcriptions (json, text, verbose_json, srt, vtt).
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "media/audio/types.h"

namespace tona::audio {

enum class ResponseFormat {
    Json,
    Text,
    VerboseJson,
    Srt,
    Vtt,
};

struct FormattedOutput {
    std::string body;
    std::string content_type;
};

// Parses OpenAI response_format values (empty defaults to Json); returns std::nullopt on unknown names.
std::optional<ResponseFormat> parse_response_format(std::string_view value);

// Formats a transcription result into the requested OpenAI wire format and MIME content type.
FormattedOutput format_transcription(const TranscriptionResult& result, ResponseFormat format,
                                     bool include_words = false, bool include_segments = true);

}  // namespace tona::audio
