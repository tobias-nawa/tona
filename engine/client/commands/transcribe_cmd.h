// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona transcribe <file> [--model ID] [--language CODE] [--format text|json|verbose_json|srt|vtt]
//                 [--diarize] [--max-speakers N] [--out FILE] [--url URL]
#pragma once

#include <cstddef>
#include <iosfwd>
#include <string>
#include <vector>

#include "client/commands/commands.h"

namespace tona::client {

// Reads binary audio from `in` in bounded chunks, failing immediately once `max_bytes` is exceeded.
bool read_audio_stream(std::istream& in, size_t max_bytes, std::string& bytes, std::string& err);

int run_transcribe(const std::vector<std::string>& args, const Env& env, Io& io);

}  // namespace tona::client
