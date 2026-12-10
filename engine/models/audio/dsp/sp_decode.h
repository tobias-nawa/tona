// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// SentencePiece BPE detokenizer and word-timestamp assembler for native audio models.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "models/audio/registry.h"

namespace tona::models::audio::dsp {

struct TimedToken {
    int32_t id = 0;
    int32_t start_frame = 0;
    int32_t end_frame = 0;
};

struct SpDecodeConfig {
    int frame_ms = 80;
    int64_t offset_ms = 0;
    int32_t blank_id = -1;
    int32_t unk_id = 0;
};

// Decodes SentencePiece tokens (handling U+2581 word boundaries and <0xNN> byte fallback tokens)
// into a trimmed transcript string and populates words_out with per-word millisecond spans.
std::string decode_sp_tokens(const std::vector<std::string>& vocab, const std::vector<TimedToken>& tokens,
                             const SpDecodeConfig& cfg, std::vector<AudioWord>& words_out);

}  // namespace tona::models::audio::dsp
