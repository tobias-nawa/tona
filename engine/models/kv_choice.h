// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The one setting for the KV row format, TONA_KV_FORMAT, the same for every model and platform: auto (also unset),
// f16, int8, int4 or k8v4. Each model states which formats it supports on each platform and which one it starts with
// (ModelFormats, one table per model beside its kv_platform.h); this file holds no model name logic. One value serves
// every model because tona.conf holds one setting while the user switches between models: a value that the loaded model
// does not support on this platform starts that model in its own default and says so in one line.
#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>

#include "base/env.h"
#include "models/kv_int8.h"
#include "models/kv_platform.h"

namespace tona::kv8 {

enum class Request { Auto, F16, Int8, Int4, K8V4 };

inline constexpr size_t kPlatformCount = 4;  // KvPlatform: Hip, Cuda, Metal, Cpu

constexpr size_t platform_index(KvPlatform p) { return static_cast<size_t>(p); }

// The words of the setup for what the user has: an AMD card, an NVIDIA card, a Mac, or no graphics card (CPU)
constexpr const char* platform_word(KvPlatform p) {
    return p == KvPlatform::Hip ? "AMD" : p == KvPlatform::Cuda ? "NVIDIA" : p == KvPlatform::Metal ? "Mac" : "CPU";
}

// The word of a format in the setting (state_name is the capitalized one of the status text)
constexpr const char* format_word(StateFormat f) {
    return f == StateFormat::None   ? "none"
           : f == StateFormat::F16  ? "f16"
           : f == StateFormat::Int8 ? "int8"
           : f == StateFormat::Int4 ? "int4"
                                    : "k8v4";
}

constexpr uint32_t format_bit(StateFormat f) { return uint32_t{1} << static_cast<uint32_t>(f); }

// The bit set of a list of formats, for the tables of the models
constexpr uint32_t formats(std::initializer_list<StateFormat> list) {
    uint32_t bits = 0;
    for (StateFormat f : list) bits |= format_bit(f);
    return bits;
}

// What one model offers: the format it starts with and the formats it supports, per platform. `model` is the name the
// one-line notice shows.
//
// A platform where the cache has one format that is no value of the setting (the 4-bit floating point cache of
// Bienenelfe, the f32 cache of a host reference) names it in `native`: any other value gives the notice and the model
// runs as it does.
struct ModelFormats {
    const char* model = "";
    std::array<StateFormat, kPlatformCount> start{StateFormat::None, StateFormat::None, StateFormat::None,
                                                  StateFormat::None};
    std::array<uint32_t, kPlatformCount> supported{};  // bit set of format_bit()
    std::array<const char*, kPlatformCount> native{};  // per platform: the one format outside the setting, or null
};

// The row of the models whose cache is int8 on a graphics card (the Ornith family, Qwen4, Bolt): AMD has that one
// format, NVIDIA also keeps F16 rows, a Mac holds F16, and the CPU reference f32 unless TONA_REF_KV8 asks for the
// rounded row (a test setting, not a value of this one)
constexpr ModelFormats int8_card_rows(const char* model) {
    using F = StateFormat;
    return {model,
            {F::Int8, F::Int8, F::F16, F::Int8},
            {formats({F::Int8}), formats({F::Int8, F::F16}), formats({F::F16}), 0},
            {nullptr, nullptr, nullptr, "f32"}};
}

// Ornith and Bolt: the row of the family, and on a Mac int8 planes too (backends/metal/kernels/kv_q8.metal), the start
// there since its quality check (research/measurements/2026-12-24-mac-ornith-kv8.md); Qwen4 keeps F16 on a Mac
constexpr ModelFormats ornith_family_rows(const char* model) {
    using F = StateFormat;
    ModelFormats m = int8_card_rows(model);
    m.start[platform_index(KvPlatform::Metal)] = F::Int8;
    m.supported[platform_index(KvPlatform::Metal)] = formats({F::Int8, F::F16});
    return m;
}

// The row of a model with one cache format on every platform, `format`
constexpr ModelFormats single_format_rows(const char* model, StateFormat format) {
    return {model,
            {format, format, format, format},
            {formats({format}), formats({format}), formats({format}), formats({format})}};
}

// The row of a model whose one cache format is no value of the setting (`native` names it)
constexpr ModelFormats native_rows(const char* model, const char* native) {
    return {model,
            {StateFormat::None, StateFormat::None, StateFormat::None, StateFormat::None},
            {},
            {native, native, native, native}};
}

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
    StateFormat format = StateFormat::Int8;  // meaningless when the model has a native format (native_only)
    bool native_only = false;                // the model's cache is its `native` format whatever the setting says
    std::string notice;                      // empty unless the request was not supported: one plain line for the log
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
    if (m.native[i] != nullptr) {
        out.native_only = true;
        if (r != Request::Auto)
            out.notice = std::string(m.model) +
                         " does not support TONA_KV_FORMAT=" + format_word(format_of(r, StateFormat::Int8)) + " on " +
                         platform_word(p) + "; its cache has one format, " + m.native[i] + ".";
        return out;
    }
    out.format = format_of(r, m.start[i]);
    if (r == Request::Auto || (m.supported[i] & format_bit(out.format)) != 0) return out;
    const StateFormat asked = out.format;
    out.format = m.start[i];
    out.notice = std::string(m.model) + " does not support TONA_KV_FORMAT=" + format_word(asked) + " on " +
                 platform_word(p) + "; " +
                 (std::has_single_bit(m.supported[i])
                      ? std::string("its cache has one format, ") + format_word(out.format)
                      : "it supports " + supported_words(m.supported[i]) + " and uses " + format_word(out.format)) +
                 ".";
    return out;
}

// The same from the environment (TONA_KV_FORMAT, read at every model load)
inline Resolved resolve_from_env(const ModelFormats& m, KvPlatform p) {
    return resolve(m, p, parse_request(tona::env::text("TONA_KV_FORMAT")));
}

// The plain line of a notice, once per process: the planners ask for the format many times while a model loads
inline void say_once(const std::string& notice) {
    if (notice.empty()) return;
    static std::mutex mu;
    static std::set<std::string> said;
    const std::lock_guard<std::mutex> lock(mu);
    if (said.insert(notice).second) std::fprintf(stderr, "%s\n", notice.c_str());
}

// The format a model uses on a platform under TONA_KV_FORMAT, with the notice said once
inline StateFormat format_from_env(const ModelFormats& m, KvPlatform p) {
    const Resolved r = resolve_from_env(m, p);
    say_once(r.notice);
    return r.format;
}

}  // namespace tona::kv8
