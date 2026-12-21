// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GGUF metadata readers and tensor shape validators shared by the native model loaders (audio, mineru).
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

namespace tona::gguf_check {

inline bool all_positive(std::initializer_list<int> vals) {
    return std::all_of(vals.begin(), vals.end(), [](int v) { return v > 0; });
}

inline bool is_power_of_two(int v) { return v > 0 && (v & (v - 1)) == 0; }

inline bool is_in_range(int v, int lo, int hi) { return v >= lo && v <= hi; }

inline bool is_finite_pos(float v) { return std::isfinite(v) && v > 0.0f; }

inline bool is_finite_in(float v, float lo, float hi) { return std::isfinite(v) && v >= lo && v <= hi; }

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

}  // namespace tona::gguf_check
