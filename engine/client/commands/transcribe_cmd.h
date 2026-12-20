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

// What `--model` and `--language` ask for, judged against the audio models installed here. `error` (non-empty) is a
// usage problem to report before anything is read or sent; `notice` is a line to print and go on; `model` is the id to
// send (a short name resolved), or the text as typed when nothing was installed to compare with.
struct AudioChoice {
    std::string model, error, notice;
};
AudioChoice check_audio_choice(const std::string& model, const std::string& language,
                               const std::vector<std::string>& installed_audio);

int run_transcribe(const std::vector<std::string>& args, const Env& env, Io& io);

}  // namespace tona::client
