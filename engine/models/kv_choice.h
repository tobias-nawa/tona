// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The one setting for the KV row format, TONA_KV_FORMAT, the same for every model and platform: auto (also unset),
// f16, int8, int4 or k8v4. Each model states which formats it supports on each platform and which one it starts with
// (ModelFormats, one table per model beside its kv_platform.h); this file holds no model name logic. One value serves
// every model because tona.conf holds one setting while the user switches between models: a value that the loaded model
// does not support on this platform starts that model in its own default and says so in one line.
#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "base/env.h"
#include "models/kv_int8.h"
#include "models/kv_platform.h"

namespace tona::kv8 {

enum class Request { Auto, F16, Int8, Int4, K8V4 };

inline constexpr size_t kPlatformCount = 4;  // KvPlatform: Hip, Cuda, Metal, Cpu

constexpr size_t platform_index(KvPlatform p) { return static_cast<size_t>(p); }

constexpr const char* platform_word(KvPlatform p) {
    return p == KvPlatform::Hip ? "HIP" : p == KvPlatform::Cuda ? "CUDA" : p == KvPlatform::Metal ? "Metal" : "CPU";
}

// The word of a format in the setting (state_name is the capitalized one of the status text)
constexpr const char* format_word(StateFormat f) {
    return f == StateFormat::F16 ? "f16" : f == StateFormat::Int8 ? "int8" : f == StateFormat::Int4 ? "int4" : "k8v4";
}

constexpr uint32_t format_bit(StateFormat f) { return uint32_t{1} << static_cast<uint32_t>(f); }

// What one model offers: the format it starts with and the formats it supports, per platform. `model` is the name the
// one-line notice shows.
struct ModelFormats {
    const char* model = "";
    std::array<StateFormat, kPlatformCount> start{};
    std::array<uint32_t, kPlatformCount> supported{};  // bit set of format_bit()
};

// The setting as a request: unset, empty and "auto" ask for the start of the model; a word nobody knows is an error
// that names the words (read at every model load)
inline Request parse_request(const char* text) {
    const std::string t = text == nullptr ? "" : text;
    if (t.empty() || t == "auto") return Request::Auto;
    if (t == "f16") return Request::F16;
    if (t == "int8") return Request::Int8;
    if (t == "int4") return Request::Int4;
    if (t == "k8v4") return Request::K8V4;
    throw std::invalid_argument("TONA_KV_FORMAT=" + t +
                                " is not a KV format; allowed values: auto, f16, int8, int4, k8v4");
}

inline StateFormat format_of(Request r, StateFormat start) {
    return r == Request::F16    ? StateFormat::F16
           : r == Request::Int8 ? StateFormat::Int8
           : r == Request::Int4 ? StateFormat::Int4
           : r == Request::K8V4 ? StateFormat::K8V4
                                : start;
}

struct Resolved {
    StateFormat format = StateFormat::Int8;
    std::string notice;  // empty unless the request was not supported: one plain line for the log
};

// "f16, int8 and k8v4" for the formats of a bit set, in the order of the enum
inline std::string supported_words(uint32_t bits) {
    std::string out;
    size_t left = 0;
    for (uint32_t f = 1; f <= static_cast<uint32_t>(StateFormat::K8V4); f++) left += (bits >> f) & 1u;
    for (uint32_t f = 1; f <= static_cast<uint32_t>(StateFormat::K8V4); f++) {
        if (!((bits >> f) & 1u)) continue;
        out += format_word(static_cast<StateFormat>(f));
        left--;
        out += left == 0 ? "" : left == 1 ? " and " : ", ";
    }
    return out;
}

// The format a model uses on a platform for a request. Auto and a supported value give that value; another value gives
// the start of the model and a notice that names the model, what it supports and what it uses.
inline Resolved resolve(const ModelFormats& m, KvPlatform p, Request r) {
    const size_t i = platform_index(p);
    Resolved out;
    out.format = format_of(r, m.start[i]);
    if (r == Request::Auto || (m.supported[i] & format_bit(out.format)) != 0) return out;
    const StateFormat asked = out.format;
    out.format = m.start[i];
    out.notice = std::string(m.model) + " does not support TONA_KV_FORMAT=" + format_word(asked) + " on " +
                 platform_word(p) + "; it supports " + supported_words(m.supported[i]) + " and uses " +
                 format_word(out.format) + ".";
    return out;
}

// The same from the environment (TONA_KV_FORMAT, read at every model load)
inline Resolved resolve_from_env(const ModelFormats& m, KvPlatform p) {
    return resolve(m, p, parse_request(tona::env::text("TONA_KV_FORMAT")));
}

}  // namespace tona::kv8
