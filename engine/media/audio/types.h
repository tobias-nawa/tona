// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared data types for local speech-to-text and speaker diarization (issue #47).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tona::audio {

constexpr int kTargetSampleRate = 16000;
constexpr size_t kMaxUploadBytes = 256ULL << 20;  // 256 MB cap matching OpenAI/Tona recording limits
constexpr int64_t kCpuDefaultMaxSeconds = 600;    // Run <=10 min clips on CPU so dictations never evict LLM VRAM

enum class AudioErrorKind {
    None = 0,
    InvalidInput,
    UnsupportedFormat,
    PayloadTooLarge,
    RuntimeMissing,
    ModelMissing,
    InferenceFailed,
};

struct AudioError {
    AudioErrorKind kind = AudioErrorKind::None;
    std::string code;
    std::string message;

    bool ok() const { return kind == AudioErrorKind::None; }
};

template <class T>
struct AudioResult {
    T value{};
    AudioError error{};

    bool ok() const { return error.ok(); }
};

struct Word {
    std::string text;
    int64_t start_ms = 0;
    int64_t end_ms = 0;
    std::string speaker;
};

struct Segment {
    std::string text;
    int64_t start_ms = 0;
    int64_t end_ms = 0;
    std::string speaker;
    std::vector<Word> words;
};

struct SpeakerSpan {
    int speaker_id = 0;  // 1-based speaker index
    int64_t start_ms = 0;
    int64_t end_ms = 0;
    float confidence = 1.0f;
};

struct TranscriptionResult {
    std::string text;
    std::string language;
    double duration_s = 0.0;
    std::vector<Segment> segments;
    std::vector<Word> words;
    // Parts of the recording that gave no text, one line each (shown to the caller, never part of `text`).
    std::vector<std::string> notes;
};

struct TranscribeRequest {
    std::string model = "parakeet-ultra";
    std::string language;
    std::string prompt;
    float temperature = 0.0f;
    bool word_timestamps = false;
    bool segment_timestamps = true;
    bool diarize = false;
    int max_speakers = 0;  // 0 = automatic (up to model limit, 8 for Nemotron-3-Diarization)
};

}  // namespace tona::audio
