// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Debug probe for the quality of a 4-bit and of a mixed 8/4-bit KV cache. The cache keeps its int8 rows and the read
// kernels stay as they are; the write rounds to fewer levels where the probe says so (-7..7 for the 4-bit arms, the
// same groups of 32 with their f32 scale = max|x| / levels), so only the quality is measured, never size or speed.
//   TONA_KV8_PROBE         k8v8 (as shipped, default), k8v4 or k4v4: the arm
//   TONA_KV8_PROBE_LAYERS  comma list of global layers (Inkling: the 8 global visits, Ministral: the layers) that take
//                          the arm; default all
//   TONA_KV8_PROBE_UNITS   comma list of units that take 4 bit instead of the arm: "3K", "3V", "3KV", "5-9K" (layer or
//                          range of layers, then K, V or KV); every other unit stays 8-bit; the arm is ignored. One
//                          format per (layer, K or V), as a real cache with fixed rows could have it.
//   TONA_KV8_PROBE_ROT     32: the rows of the arm are rounded in the basis of an orthonormal Hadamard transform over
//   each group
//                          of 32 (H x, round, H again: the rotation is its own inverse), then stored as int8 again;
//                          the read kernels stay as they are, so this models a rotated cache up to one more 8-bit
//                          rounding
//   TONA_KV8_PROBE_RANGES  file of lines "first last" (positions, last exclusive): the arm applies to the rows written
//                          there, every other row stays 8-bit (the origin of a text: system prompt 8-bit, tool output
//                          4-bit)
// The rounding itself is one function pair (`probe_scale` here for the host and the oracle, `kv8_store_wave` on the
// HIP side), so another rule from the literature (other group size, asymmetric, rotated K) is one more arm there.
// Host only; the CPU oracle rounds with the same function (arm and layers only: it throws for RANGES).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "models/kv_int8.h"

namespace tona::kv8 {

constexpr int kProbeLowLevels = 7;  // 15 levels, -7..7

// The scale of a group with the largest magnitude m at `levels` levels per sign: the one rounding rule of the probe
TONA_KV8_FN float probe_scale(float m, int levels) { return m > 0.0f ? m / (float)levels : 1.0f; }

struct Probe {
    bool k_low = false, v_low = false;  // the arm: K and/or V of the layers in `layers` take the low levels
    std::vector<int> layers;            // empty: every layer
    struct Unit {
        int first, last;
        bool k, v;
    };
    std::vector<Unit>
        units;  // non-empty: exactly these (layer, K or V) are 4-bit, the arm and the layer list are ignored
    std::vector<std::pair<int64_t, int64_t>> ranges;
    bool has_ranges = false;
    int rot = 0;  // 0 or 32

    bool layer_in(int layer) const {
        if (layers.empty()) return true;
        for (int l : layers)
            if (l == layer) return true;
        return false;
    }
    // Level count of K or V of this layer when the arm applies to every written row
    int arm_levels(int layer, bool is_v) const {
        if (!units.empty()) {
            for (const Unit& u : units)
                if (layer >= u.first && layer <= u.last && (is_v ? u.v : u.k)) return kProbeLowLevels;
            return kLevels;
        }
        return layer_in(layer) && (is_v ? v_low : k_low) ? kProbeLowLevels : kLevels;
    }
    // Level count of a row written at position pos: the arm, with RANGES only inside them
    int write_levels(int layer, bool is_v, int64_t pos) const {
        if (!has_ranges) return arm_levels(layer, is_v);
        for (const auto& r : ranges)
            if (pos >= r.first && pos < r.second) return arm_levels(layer, is_v);
        return kLevels;
    }
};

inline void parse_arm(Probe& p, const std::string& a) {
    if (a == "k8v4")
        p.v_low = true;
    else if (a == "k4v4")
        p.k_low = p.v_low = true;
    else if (a != "k8v8")
        throw std::runtime_error("TONA_KV8_PROBE: expected k8v8, k8v4 or k4v4, got " + a);
}

// "3K", "5-9V", "12KV": a layer or a range of layers, then K, V or KV
inline Probe::Unit parse_unit(const std::string& t) {
    const size_t cut = t.find_first_of("KV");
    const std::string kv = cut == std::string::npos ? "" : t.substr(cut);
    if (cut == 0 || (kv != "K" && kv != "V" && kv != "KV"))
        throw std::runtime_error("TONA_KV8_PROBE_UNITS: bad unit " + t);
    const std::string range = t.substr(0, cut);
    const size_t dash = range.find('-');
    const int first = std::stoi(range.substr(0, dash));
    const int last = dash == std::string::npos ? first : std::stoi(range.substr(dash + 1));
    return {first, last, kv.find('K') != std::string::npos, kv.find('V') != std::string::npos};
}

inline void parse_ranges(Probe& p, const char* path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error(std::string("TONA_KV8_PROBE_RANGES: cannot read ") + path);
    p.has_ranges = true;
    for (int64_t s, e; f >> s >> e;) p.ranges.emplace_back(s, e);
}

inline Probe parse_probe(const char* arm, const char* layers, const char* ranges, const char* rot = nullptr,
                         const char* units = nullptr) {
    Probe p;
    parse_arm(p, arm && *arm ? arm : "k8v8");
    if (layers && *layers) {
        std::stringstream ss(layers);
        for (std::string t; std::getline(ss, t, ',');) p.layers.push_back(std::stoi(t));
    }
    if (units && *units) {
        std::stringstream ss(units);
        for (std::string t; std::getline(ss, t, ',');) p.units.push_back(parse_unit(t));
    }
    if (rot && *rot) {
        p.rot = std::stoi(rot);
        if (p.rot != 0 && p.rot != 32)
            throw std::runtime_error("TONA_KV8_PROBE_ROT: expected 0 or 32 (blocks of 64 need a cross-wave transform)");
    }
    if (ranges && *ranges) parse_ranges(p, ranges);
    return p;
}

inline const Probe& probe() {
    static const Probe p = parse_probe(std::getenv("TONA_KV8_PROBE"), std::getenv("TONA_KV8_PROBE_LAYERS"),
                                       std::getenv("TONA_KV8_PROBE_RANGES"), std::getenv("TONA_KV8_PROBE_ROT"),
                                       std::getenv("TONA_KV8_PROBE_UNITS"));
    return p;
}

// The CPU oracle: level count of K or V of one layer. Only the plain arms exist here.
inline int oracle_levels(int layer, bool is_v) {
    const Probe& p = probe();
    if (p.has_ranges || p.rot) throw std::runtime_error("TONA_KV8_PROBE: the CPU oracle has no RANGES or ROT arm");
    return p.arm_levels(layer, is_v);
}

// x [n_vec][hd] replaced by what a cache with `levels` per sign would hand back (round_trip for another level count)
inline void round_trip_levels(float* x, int n_vec, int hd, int levels) {
    for (int i = 0; i < n_vec; i++)
        for (int g = 0; g < hd / kGroup; g++) {
            float* p = x + (int64_t)i * hd + g * kGroup;
            float m = 0.0f;
            for (int j = 0; j < kGroup; j++) m = std::fabs(p[j]) > m ? std::fabs(p[j]) : m;
            const float sc = probe_scale(m, levels);
            for (int j = 0; j < kGroup; j++) p[j] = dequantize(quantize(p[j], sc), sc);
        }
}

}  // namespace tona::kv8
