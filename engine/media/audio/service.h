// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// High-level AudioService: decode -> transcribe -> optional diarization merge (issue #47).
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "media/audio/types.h"

namespace tona::models::audio {
class AudioModel;
}  // namespace tona::models::audio

namespace tona::audio {

// Rule 9 continuous cached ASR backend cap: 1 on <= 16 GB RAM, scaling by 1 per 16 GiB up to 4 on 64+ GB.
size_t max_cached_audio_backends_for_ram(uint64_t host_ram_bytes);
size_t default_max_cached_audio_backends();

// Abstract speech-to-text and diarization backend so unit tests can inject deterministic mocks.
class AudioBackend {
public:
    virtual ~AudioBackend() = default;
    virtual AudioResult<TranscriptionResult> transcribe(const std::vector<float>& pcm16k,
                                                        const TranscribeRequest& req) = 0;
    virtual AudioResult<std::vector<SpeakerSpan>> diarize(const std::vector<float>& pcm16k, int max_speakers) = 0;
};

struct ServiceConfig {
    std::string models_dir;
    std::string default_model = "parakeet-ultra";
    std::string diarization_model = "nemotron-3-diarization";
    // Optional explicit local GGUF paths for CLI/tests (never populated from network requests).
    std::string asr_model_path;
    std::string diarization_model_path;
    // 0: derive continuously from host RAM via default_max_cached_audio_backends().
    size_t max_cached_backends = 0;
    // Opportunistic idle eviction window for cached ASR/diarization models (0 disables automatic eviction).
    std::chrono::milliseconds idle_unload{std::chrono::minutes(10)};
};

// Strict allowlist for network-supplied speech model ids: ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$ without "..".
bool is_valid_audio_model_id(std::string_view model_id);

// Resolves a speech model id (e.g. "parakeet-ultra") to a local GGUF file path inside models_dir, or empty if absent.
std::string resolve_audio_model_path(const std::string& model_id, const std::string& models_dir);

// Resolves default_id first, then falls back to another installed ASR model (e.g. "cohere-transcribe-2.0").
std::string resolve_default_audio_model(const std::string& default_id, const std::string& models_dir,
                                        std::string* resolved_id = nullptr);

class AudioService {
public:
    explicit AudioService(ServiceConfig cfg = {});
    // Test constructor injecting a deterministic AudioBackend (no GGUF needed).
    explicit AudioService(std::shared_ptr<AudioBackend> backend, ServiceConfig cfg = {});
    ~AudioService();

    AudioResult<TranscriptionResult> transcribe_bytes(std::string_view audio_bytes, const std::string& filename,
                                                      const TranscribeRequest& req);

    // Evicts cached ASR backends and the shared diarization model idle for at least max_idle. Returns evicted count.
    size_t evict_idle(std::chrono::milliseconds max_idle);
    // Immediately releases all cached ASR backends and the shared diarization model.
    void unload_all();

    const ServiceConfig& config() const { return cfg_; }
    bool has_injected_backend() const { return injected_ != nullptr; }
    size_t max_cached_backends() const { return max_cached_; }
    size_t cached_backend_count() const;
    bool has_diar_model() const;
    size_t diar_load_count() const;

    using ModelLoader = std::function<std::unique_ptr<tona::models::audio::AudioModel>(const std::string&)>;
    void set_model_loader_for_test(ModelLoader loader);
    // Replaces steady_clock::now() for the idle and last-used times, so eviction tests do not depend on thread timing.
    using Clock = std::function<std::chrono::steady_clock::time_point()>;
    void set_clock_for_test(Clock clock) {
        std::lock_guard lk(mu_);
        clock_ = std::move(clock);
    }

private:
    struct SharedDiarizer;
    class BackendLease {
    public:
        BackendLease() = default;
        BackendLease(AudioService* svc, std::string id, std::shared_ptr<AudioBackend> backend);
        BackendLease(const BackendLease&) = delete;
        BackendLease& operator=(const BackendLease&) = delete;
        BackendLease(BackendLease&& other) noexcept;
        BackendLease& operator=(BackendLease&& other) noexcept;
        ~BackendLease();

        AudioBackend* operator->() const { return backend_.get(); }
        explicit operator bool() const { return backend_ != nullptr; }

    private:
        void release() noexcept;

        AudioService* svc_ = nullptr;
        std::string id_;
        std::shared_ptr<AudioBackend> backend_;
    };

    class DiarizerLease {
    public:
        DiarizerLease() = default;
        DiarizerLease(AudioService* svc, std::shared_ptr<SharedDiarizer> diar);
        DiarizerLease(const DiarizerLease&) = delete;
        DiarizerLease& operator=(const DiarizerLease&) = delete;
        DiarizerLease(DiarizerLease&& other) noexcept;
        DiarizerLease& operator=(DiarizerLease&& other) noexcept;
        ~DiarizerLease();

        SharedDiarizer* operator->() const { return diar_.get(); }
        explicit operator bool() const { return diar_ != nullptr; }

    private:
        void release() noexcept;

        AudioService* svc_ = nullptr;
        std::shared_ptr<SharedDiarizer> diar_;
    };

    struct CacheEntry {
        std::shared_ptr<AudioBackend> backend;
        std::chrono::steady_clock::time_point last_used;
        size_t in_use = 0;
    };

    AudioResult<BackendLease> get_backend(const std::string& model_id);
    AudioResult<std::shared_ptr<AudioBackend>> create_backend_locked(const std::string& asr_path) const;
    AudioResult<DiarizerLease> get_diarizer();
    AudioResult<std::vector<SpeakerSpan>> diarize_native(const std::vector<float>& pcm16k, int max_speakers);
    void release_backend(const std::string& id, const std::shared_ptr<AudioBackend>& backend) noexcept;
    void release_diarizer(const std::shared_ptr<SharedDiarizer>& diar) noexcept;
    size_t evict_idle_locked(std::chrono::milliseconds max_idle, std::chrono::steady_clock::time_point now);
    void evict_for_capacity_locked();
    void touch_order_locked(const std::string& id);
    std::chrono::steady_clock::time_point now_locked() const {
        return clock_ ? clock_() : std::chrono::steady_clock::now();
    }

    ServiceConfig cfg_;
    size_t max_cached_ = 1;
    mutable std::mutex mu_;
    std::shared_ptr<AudioBackend> injected_;
    ModelLoader model_loader_;
    Clock clock_;
    std::map<std::string, CacheEntry> cache_;
    std::vector<std::string> cache_order_;
    std::shared_ptr<SharedDiarizer> diar_model_;
    std::chrono::steady_clock::time_point diar_last_used_{};
    size_t diar_in_use_ = 0;
    size_t diar_loads_ = 0;
};

}  // namespace tona::audio
