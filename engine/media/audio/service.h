// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// High-level AudioService: decode -> transcribe -> optional diarization merge (issue #47).
#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "media/audio/transcribe_dyn.h"
#include "media/audio/types.h"

namespace tona::audio {

inline constexpr size_t kMaxCachedAudioBackends = 8;

struct ServiceConfig {
    std::string library_path;
    std::string models_dir;
    std::string default_model = "parakeet-ultra";
    std::string diarization_model = "nemotron-3-diarization";
    // Optional explicit local GGUF paths for CLI/tests (never populated from network requests).
    std::string asr_model_path;
    std::string diarization_model_path;
};

// Strict allowlist for network-supplied speech model ids: ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$ without "..".
bool is_valid_audio_model_id(std::string_view model_id);

// Resolves a speech model id (e.g. "parakeet-ultra") to a local GGUF file path inside models_dir, or empty if absent.
std::string resolve_audio_model_path(const std::string& model_id, const std::string& models_dir);

class AudioService {
public:
    explicit AudioService(ServiceConfig cfg = {});
    // Test constructor injecting a deterministic AudioBackend (no libtranscribe or GGUF needed).
    explicit AudioService(std::shared_ptr<AudioBackend> backend, ServiceConfig cfg = {});

    AudioResult<TranscriptionResult> transcribe_bytes(std::string_view audio_bytes, const std::string& filename,
                                                      const TranscribeRequest& req);

    const ServiceConfig& config() const { return cfg_; }
    bool has_injected_backend() const { return injected_ != nullptr; }

private:
    AudioResult<std::shared_ptr<AudioBackend>> get_backend(const std::string& model_id);
    AudioResult<std::shared_ptr<AudioBackend>> create_backend_locked(const std::string& asr_path);

    ServiceConfig cfg_;
    std::mutex mu_;
    std::shared_ptr<AudioBackend> injected_;
    std::shared_ptr<TranscribeLibrary> lib_;
    std::map<std::string, std::shared_ptr<AudioBackend>> cache_;
    std::vector<std::string> cache_order_;
};

}  // namespace tona::audio
