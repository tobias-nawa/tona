// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared GGUF tensor shape and element-count validators for audio model loaders.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "gguf/gguf.h"

namespace tona::models::audio {

// Max acoustic frame step (60 s in ms); real ASR and diarization models use 10 to 80 ms.
constexpr int64_t kMaxAudioFrameMs = 60000;
// Max STFT FFT size and mel filterbank rows; real audio models use n_fft <= 2048 and n_mels <= 128.
constexpr int kMaxAudioFftSize = 65536;
constexpr int kMaxAudioMels = 4096;

inline bool all_positive(std::initializer_list<int> vals) {
    return std::all_of(vals.begin(), vals.end(), [](int v) { return v > 0; });
}

inline bool is_power_of_two(int v) { return v > 0 && (v & (v - 1)) == 0; }

inline bool is_in_range(int v, int lo, int hi) { return v >= lo && v <= hi; }

inline bool is_finite_pos(float v) { return std::isfinite(v) && v > 0.0f; }

inline bool is_finite_in(float v, float lo, float hi) { return std::isfinite(v) && v >= lo && v <= hi; }

struct AudioFrontendParams {
    int sample_rate = 0;
    int n_fft = 0;
    int win_length = 0;
    int hop_length = 0;
    int n_mels = 0;
    float pre_emphasis = 0.0f;
};

inline bool valid_audio_frontend(const AudioFrontendParams& p) {
    return all_positive({p.sample_rate, p.n_fft, p.win_length, p.hop_length, p.n_mels}) && p.n_fft >= 2 &&
           p.n_fft <= kMaxAudioFftSize && is_power_of_two(p.n_fft) && p.win_length <= p.n_fft &&
           p.n_mels <= kMaxAudioMels && is_finite_in(p.pre_emphasis, 0.0f, 1.0f);
}

inline bool valid_mel_freq_range(int sample_rate, float f_min, float f_max) {
    return std::isfinite(f_min) && std::isfinite(f_max) && f_min >= 0.0f && f_max > f_min &&
           static_cast<double>(f_max) <= static_cast<double>(sample_rate) * 0.5;
}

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

inline float get_float_or(const Gguf& g, const std::string& key, float fallback) {
    auto it = g.kv().find(key);
    if (it == g.kv().end()) return fallback;
    if (const auto* d = std::get_if<double>(&it->second.v)) {
        if (std::isnan(*d)) return std::numeric_limits<float>::quiet_NaN();
        constexpr double kFltMax = static_cast<double>(std::numeric_limits<float>::max());
        if (*d > kFltMax) return std::numeric_limits<float>::infinity();
        if (*d < -kFltMax) return -std::numeric_limits<float>::infinity();
        return static_cast<float>(*d);
    }
    if (const auto* u = std::get_if<uint64_t>(&it->second.v)) return static_cast<float>(*u);
    if (const auto* i = std::get_if<int64_t>(&it->second.v)) return static_cast<float>(*i);
    return fallback;
}

inline std::string get_str_or(const Gguf& g, const std::string& key, const std::string& fallback) {
    auto it = g.kv().find(key);
    if (it == g.kv().end()) return fallback;
    if (const auto* s = std::get_if<std::string>(&it->second.v)) return *s;
    return fallback;
}

inline std::vector<std::string> get_str_array_or(const Gguf& g, const std::string& key) {
    std::vector<std::string> out;
    auto it = g.kv().find(key);
    if (it == g.kv().end()) return out;
    const auto* arr = std::get_if<GgufArray>(&it->second.v);
    if (!arr) return out;
    out.reserve(arr->size());
    for (const auto& item : *arr) {
        if (const auto* s = std::get_if<std::string>(&item.v)) out.push_back(*s);
    }
    return out;
}

inline std::vector<int32_t> get_checked_i32_array_or(const Gguf& g, const char* tag, const std::string& key) {
    std::vector<int32_t> out;
    if (!g.has(key)) return out;
    const auto raw = g.get_int_array(key);
    out.reserve(raw.size());
    for (int64_t v : raw) {
        if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
            throw std::runtime_error(std::string(tag) + ": integer array '" + key + "' entry out of range");
        }
        out.push_back(static_cast<int32_t>(v));
    }
    return out;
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
