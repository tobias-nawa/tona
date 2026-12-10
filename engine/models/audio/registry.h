// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Native audio model interfaces and backend registry for engine/models/audio/ (issue #726).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tona::models::audio {

inline constexpr int kAudioSampleRate = 16000;

struct AudioWord {
    std::string text;
    int64_t start_ms = 0;
    int64_t end_ms = 0;
};

struct AudioSegment {
    std::string text;
    int64_t start_ms = 0;
    int64_t end_ms = 0;
    std::vector<AudioWord> words;
};

struct AudioTranscript {
    std::string text;
    std::string language;
    double duration_s = 0.0;
    std::vector<AudioSegment> segments;
    std::vector<AudioWord> words;
};

struct AudioSpeakerSpan {
    int speaker_id = 0;  // 1-based speaker index
    int64_t start_ms = 0;
    int64_t end_ms = 0;
    float confidence = 1.0f;
};

struct AudioRunOptions {
    std::string language;
    std::string prompt;
    int n_threads = 0;
    bool word_timestamps = true;
    bool deterministic = false;
    int max_speakers = 0;
};

enum class AudioRole {
    Asr,
    Diarization,
};

class AudioModel {
public:
    virtual ~AudioModel() = default;
    virtual std::string architecture() const = 0;
    virtual std::string backend() const = 0;
    virtual AudioRole role() const = 0;

    virtual AudioTranscript transcribe(const float* pcm16k, size_t n_samples, const AudioRunOptions& opts);
    virtual std::vector<AudioSpeakerSpan> diarize(const float* pcm16k, size_t n_samples, const AudioRunOptions& opts);
};

class AudioEngineBackend {
public:
    virtual ~AudioEngineBackend() = default;
    virtual std::string name() const = 0;
    virtual bool available() const = 0;
    virtual std::unique_ptr<AudioModel> load(const std::string& gguf_path, int device = 0) = 0;
};

// Backend-registered GPU audio factory: backends register themselves in register_builtin() so
// models/audio stays free of backend-specific headers and #ifdefs.
using BackendFactory = std::function<std::unique_ptr<AudioModel>(const std::string& gguf_path, int device)>;
using BackendProbe = std::function<bool()>;

void register_backend(const std::string& name, BackendFactory factory, BackendProbe probe = {});
bool has_backend(const std::string& name);
bool probe_backend(const std::string& name);
std::unique_ptr<AudioModel> create_backend(const std::string& name, const std::string& gguf_path, int device = 0);

// Loads any supported native audio GGUF model on CPU by inspecting general.architecture.
std::unique_ptr<AudioModel> load_cpu_model(const std::string& gguf_path);

// Resolves CPU thread count (explicit > TONA_AUDIO_THREADS > half physical cores clamped to [1, 8]).
int resolve_audio_threads(int requested = 0);

// Returns true when TONA_DETERMINISTIC=1 is active or opts.deterministic is set.
bool is_deterministic(const AudioRunOptions& opts);

}  // namespace tona::models::audio
