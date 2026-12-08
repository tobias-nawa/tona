// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// High-level AudioService: decode -> transcribe -> optional diarization merge (issue #47).
#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

#include "media/audio/transcribe_dyn.h"
#include "media/audio/types.h"

namespace tona::audio {

struct ServiceConfig {
    std::string library_path;
    std::string models_dir;
    std::string default_model = "parakeet-ultra";
    std::string diarization_model = "nemotron-3-diarization";
};

// Resolves a speech model id (e.g. "parakeet-ultra") to a local GGUF file path, or empty if absent.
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

    ServiceConfig cfg_;
    std::mutex mu_;
    std::shared_ptr<AudioBackend> injected_;
    std::shared_ptr<TranscribeLibrary> lib_;
    std::map<std::string, std::shared_ptr<AudioBackend>> cache_;
};

}  // namespace tona::audio
