// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona transcribe <file> [--model ID] [--language CODE] [--format text|json|verbose_json|srt|vtt]
//                 [--diarize] [--max-speakers N] [--out FILE] [--url URL]
#pragma once

#include <string>
#include <vector>

#include "client/commands/commands.h"

namespace tona::client {

int run_transcribe(const std::vector<std::string>& args, const Env& env, Io& io);

}  // namespace tona::client
