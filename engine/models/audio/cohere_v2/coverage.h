// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Finds speech that the first decoding pass left without words (for example the second language of a recording) and
// decodes it again as its own span, so each part gets its own language decision.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "models/audio/cohere_v2/chunker.h"
#include "models/audio/registry.h"

namespace tona::models::audio::cohere_v2 {

struct SpeechRun {
    size_t start = 0;  // samples
    size_t end = 0;
};

// Stretches of the signal that stand out from the noise floor of the recording itself (see coverage.cpp for the
// level rule); pauses shorter than 0.3 s do not split a run, runs shorter than 0.2 s are dropped. A recording that is
// all noise or all silence has no runs.
std::vector<SpeechRun> find_speech_runs(const float* pcm16k, size_t n_samples, int sample_rate);

// Groups of neighboring runs that have no word starting in or just before them and that are at least 1 s long in
// total. Two runs without a covered run between them become one group.
std::vector<SpeechRun> find_uncovered_runs(const std::vector<SpeechRun>& runs, const std::vector<AudioWord>& words,
                                           int sample_rate);

// Decodes one span; returns false when the span gave no text.
using DecodeSpanFn = std::function<bool(const ChunkSpan& span, ChunkResult& out)>;

// A part decoded in the second pass. It replaces the first-pass words that start in [from_ms, to_ms) (none when the
// part sat in a gap) and is inserted at that place in the first-pass text.
struct RecoveredPart {
    int64_t from_ms = 0;
    int64_t to_ms = 0;
    std::string text;
    std::vector<AudioWord> words;
};

// What the second pass works on: the recording, the chunk plan, and its speech runs.
struct SpeechInput {
    const float* pcm16k = nullptr;
    size_t n_samples = 0;
    ChunkerConfig cfg;
    std::vector<SpeechRun> runs;
};

struct Recovery {
    std::vector<RecoveredPart> parts;
    std::vector<std::string> notes;  // one line for each stretch that still gives no text
};

// Decodes the uncovered speech again and merges the new words into `words` (sorted by start). A covered run that
// sits within 1 s of an uncovered group is decoded with it (one sentence split by a pause stays one span), as long as
// the result has words for every run of the span. Returns true when `words` changed.
bool recover_uncovered_speech(const SpeechInput& in, const DecodeSpanFn& decode, std::vector<AudioWord>& words,
                              Recovery& out);

// Puts the recovered parts into the first-pass text and keeps that text as it was everywhere else. `first_words` are
// the first-pass words before the recovery. When the words do not match the text token for token, the words are
// joined instead.
std::string splice_recovered_text(const std::string& text, const std::vector<AudioWord>& first_words,
                                  const std::vector<RecoveredPart>& parts, bool no_space_language,
                                  const std::vector<AudioWord>& merged_words);

}  // namespace tona::models::audio::cohere_v2
