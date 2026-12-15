// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared GGUF tensor shape and element-count validators for audio model loaders.
#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <variant>

#include "gguf/gguf.h"

namespace tona::models::audio {

// Max acoustic frame step (60 s in ms); real ASR and diarization models use 10 to 80 ms.
constexpr int64_t kMaxAudioFrameMs = 60000;

// Computes (hop_samples * subsampling * 1000) / sample_rate in 64-bit arithmetic without signed overflow.
// Returns 0 when inputs are non-positive, hop_samples * subsampling exceeds int, or frame_ms is out of range.
inline int checked_audio_frame_ms(int hop_samples, int subsampling, int sample_rate) {
    if (hop_samples <= 0 || subsampling <= 0 || sample_rate <= 0) return 0;
    const int64_t samples_per_frame = static_cast<int64_t>(hop_samples) * static_cast<int64_t>(subsampling);
    if (samples_per_frame > std::numeric_limits<int>::max()) return 0;
    const int64_t frame_ms = (samples_per_frame * 1000) / static_cast<int64_t>(sample_rate);
    if (frame_ms <= 0 || frame_ms > kMaxAudioFrameMs) return 0;
    return static_cast<int>(frame_ms);
}

inline int get_checked_int_or(const Gguf& g, const char* tag, const std::string& key, int fallback) {
    auto it = g.kv().find(key);
    if (it == g.kv().end()) return fallback;
    if (const auto* u = std::get_if<uint64_t>(&it->second.v)) {
        if (*u > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error(std::string(tag) + ": integer key '" + key + "' out of range");
        }
        return static_cast<int>(*u);
    }
    if (const auto* i = std::get_if<int64_t>(&it->second.v)) {
        if (*i < std::numeric_limits<int>::min() || *i > std::numeric_limits<int>::max()) {
            throw std::runtime_error(std::string(tag) + ": integer key '" + key + "' out of range");
        }
        return static_cast<int>(*i);
    }
    return fallback;
}

inline const TensorInfo* req_tensor(const Gguf& g, const char* tag, const std::string& name) {
    const TensorInfo* t = g.find(name);
    if (!t) throw std::runtime_error(std::string(tag) + ": missing tensor '" + name + "'");
    return t;
}

inline const float* req_f32_elems(const Gguf& g, const char* tag, const std::string& name, uint64_t expected) {
    const TensorInfo* t = req_tensor(g, tag, name);
    if (t->type != 0) throw std::runtime_error(std::string(tag) + ": expected F32 tensor '" + name + "'");
    if (t->elements() != expected) {
        throw std::runtime_error(std::string(tag) + ": unexpected element count for '" + name + "'");
    }
    return reinterpret_cast<const float*>(t->data);
}

inline const TensorInfo* req_linear_2d(const Gguf& g, const char* tag, const std::string& name, uint64_t in_dim,
                                       uint64_t out_dim) {
    const TensorInfo* t = req_tensor(g, tag, name);
    if (t->dims.size() < 2 || t->dims[0] != in_dim || t->dims[1] != out_dim) {
        throw std::runtime_error(std::string(tag) + ": unexpected shape for '" + name + "'");
    }
    return t;
}

inline const TensorInfo* req_pointwise_linear(const Gguf& g, const char* tag, const std::string& name, uint64_t in_dim,
                                              uint64_t out_dim) {
    const TensorInfo* t = req_tensor(g, tag, name);
    if (t->dims.size() == 3 && t->dims[0] == 1 && t->dims[1] == in_dim && t->dims[2] == out_dim) return t;
    if (t->dims.size() == 2 && t->dims[0] == in_dim && t->dims[1] == out_dim) return t;
    throw std::runtime_error(std::string(tag) + ": unexpected shape for '" + name + "'");
}

}  // namespace tona::models::audio
