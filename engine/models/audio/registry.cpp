// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/registry.h"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#include "base/env.h"
#include "gguf/gguf.h"
#include "models/audio/cohere_v2/model.h"
#include "models/audio/nemotron_diar/model.h"
#include "models/audio/parakeet/model.h"

namespace tona::models::audio {

namespace {

struct RegisteredBackend {
    BackendFactory factory;
    BackendProbe probe;
};

struct RegistryState {
    std::mutex mu;
    std::map<std::string, RegisteredBackend> entries;
};

RegistryState& registry() {
    static RegistryState state;
    return state;
}

}  // namespace

AudioTranscript AudioModel::transcribe(const float*, size_t, const AudioRunOptions&) {
    throw std::runtime_error("AudioModel(" + architecture() + "): transcribe is not supported");
}

std::vector<AudioSpeakerSpan> AudioModel::diarize(const float*, size_t, const AudioRunOptions&) {
    throw std::runtime_error("AudioModel(" + architecture() + "): diarize is not supported");
}

void register_backend(const std::string& name, BackendFactory factory, BackendProbe probe) {
    auto& r = registry();
    std::lock_guard lk(r.mu);
    if (!factory) {
        r.entries.erase(name);
        return;
    }
    r.entries[name] = RegisteredBackend{std::move(factory), std::move(probe)};
}

bool has_backend(const std::string& name) {
    auto& r = registry();
    std::lock_guard lk(r.mu);
    return r.entries.contains(name);
}

bool probe_backend(const std::string& name) {
    BackendProbe probe;
    {
        auto& r = registry();
        std::lock_guard lk(r.mu);
        auto it = r.entries.find(name);
        if (it == r.entries.end()) return false;
        probe = it->second.probe;
    }
    return probe ? probe() : true;
}

std::unique_ptr<AudioModel> create_backend(const std::string& name, const std::string& gguf_path, int device) {
    BackendFactory factory;
    {
        auto& r = registry();
        std::lock_guard lk(r.mu);
        auto it = r.entries.find(name);
        if (it == r.entries.end()) {
            throw std::runtime_error("audio backend '" + name + "' is not registered");
        }
        factory = it->second.factory;
    }
    return factory(gguf_path, device);
}

std::unique_ptr<AudioModel> load_cpu_model(const std::string& gguf_path) {
    auto gguf = std::make_unique<Gguf>(gguf_path);
    const std::string arch = gguf->get_string("general.architecture");
    if (arch == "parakeet") {
        return parakeet::load_parakeet_cpu(std::move(gguf));
    }
    if (arch == "cohere_v2") {
        return cohere_v2::load_cohere_v2_cpu(std::move(gguf));
    }
    if (arch == "nemotron3_diar") {
        return nemotron_diar::load_nemotron_diar_cpu(std::move(gguf));
    }
    throw std::runtime_error("unsupported native audio GGUF architecture: " + arch);
}

int resolve_audio_threads(int requested) {
    if (requested > 0) return requested;
    if (const char* env_t = tona::env::text("TONA_AUDIO_THREADS"); env_t && *env_t) {
        char* end = nullptr;
        const long parsed = std::strtol(env_t, &end, 10);
        if (end != env_t && *end == '\0' && parsed > 0) {
            return static_cast<int>(std::min<long>(parsed, 64));
        }
    }
    const unsigned hw = std::thread::hardware_concurrency();
    const int half = std::max(1, static_cast<int>(hw / 4));  // half of physical cores on 2-way SMT CPUs
    return std::clamp(half, 1, 8);
}

bool is_deterministic(const AudioRunOptions& opts) {
    if (opts.deterministic) return true;
    const char* det = tona::env::text("TONA_DETERMINISTIC");
    return det && det[0] == '1' && det[1] == '\0';
}

}  // namespace tona::models::audio
