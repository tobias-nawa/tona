// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Mel, encoder, decoder, and word alignment for one audio span of Cohere Transcribe 2.0.
#pragma once

#include <cstddef>
#include <string>

#include "models/audio/cohere_v2/chunker.h"
#include "models/audio/cohere_v2/model.h"
#include "models/audio/dsp/mel.h"
#include "models/audio/registry.h"

namespace tona::models::audio::cohere_v2 {

struct TranscribeCtx {
    const CohereHparams* hp = nullptr;
    const CohereWeights* w = nullptr;
    const dsp::MelConfig* mel_cfg = nullptr;
    const AudioRunOptions* opts = nullptr;
    bool need_ts = false;
    int n_threads = 1;
};

// Decodes one span and writes its text and words (times relative to the whole recording) to `out`. `detected_lang`
// receives the language of this span. Returns false when the span gave no text.
bool transcribe_one_chunk(const TranscribeCtx& ctx, const float* pcm16k, const ChunkSpan& span,
                          std::string& detected_lang, ChunkResult& out);

}  // namespace tona::models::audio::cohere_v2
