// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Energy-guided audio chunker (35 s max clip / 5 s overlap) and word-overlap stitcher for Cohere Transcribe 2.0.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "models/audio/registry.h"

namespace tona::models::audio::cohere_v2 {

struct ChunkSpan {
    size_t start = 0;
    size_t end = 0;
    size_t cut_sample = 0;  // quiet midpoint shared with next chunk (0 for the last chunk)
};

struct ChunkerConfig {
    int sample_rate = 16000;
    float max_clip_s = 35.0f;
    float overlap_s = 5.0f;
    int energy_window_samples = 1600;
};

struct ChunkResult {
    std::string text;
    int64_t start_ms = 0;
    int64_t end_ms = 0;
    int64_t cut_ms = 0;  // midpoint between this chunk and the next (0 for the last chunk)
    std::vector<AudioWord> words;
};

// Splits pcm16k into overlapping chunks of at most max_clip_s, centering each overlap at a minimum-energy window.
std::vector<ChunkSpan> plan_energy_chunks(const float* pcm16k, size_t n_samples, const ChunkerConfig& cfg);

// Joins word texts with single spaces (no separator for languages written without spaces).
std::string join_words_text(const std::vector<AudioWord>& words, bool no_space_language);

// Stitches overlapping chunk transcripts and word timestamps into one merged transcript and word list.
void stitch_chunk_results(const std::vector<ChunkResult>& chunks, bool no_space_language, std::string& text_out,
                          std::vector<AudioWord>& words_out);

}  // namespace tona::models::audio::cohere_v2
