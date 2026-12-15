// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Internal automaton helpers shared between schema_automaton.cpp and schema_mask.cpp.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "server/schema/json_schema.h"

namespace tona::server::schema::detail {

enum Phase : uint8_t {
    kValStart = 0,
    kKeyword,
    kNumAfterSign,
    kNumZero,
    kNumIntDigits,
    kNumFracStart,
    kNumFracDigits,
    kNumExpStart,
    kNumExpSign,
    kNumExpDigits,
    kStrBody,
    kStrEscape,
    kStrHex,
    kEnumMatch,
    kArrAfterOpen,
    kArrAfterItem,
    kArrAfterComma,
    kObjAfterOpen,
    kObjKey,
    kObjAfterKey,
    kObjAfterVal,
    kObjAfterComma,
};

enum Utf8Sub : uint8_t {
    kUtf8Ready = 0,
    kUtf8Cont1 = 1,
    kUtf8Cont2 = 2,
    kUtf8Cont3 = 3,
    kUtf8E0 = 4,
    kUtf8ED = 5,
    kUtf8F0 = 6,
    kUtf8F4 = 7,
};

struct FirstBytes {
    std::array<uint64_t, 4> bits{};
    bool plain_str = false;

    void set(uint8_t b) { bits[b >> 6] |= uint64_t{1} << (b & 63); }
    void set_range(uint8_t lo, uint8_t hi) {
        for (int b = lo; b <= hi; b++) set(static_cast<uint8_t>(b));
    }
    void set_ws() { set(' '), set('\t'), set('\n'), set('\r'); }
    bool test(uint8_t b) const { return (bits[b >> 6] & (uint64_t{1} << (b & 63))) != 0; }
};

struct NodeBitset {
    std::vector<uint64_t> words;

    explicit NodeBitset(size_t n_nodes) : words((n_nodes + 63) / 64, 0) {}

    // Returns true if node was newly marked, false if already visited or out of bounds.
    bool mark(uint16_t node) {
        const size_t idx = node >> 6;
        if (idx >= words.size()) return false;
        const uint64_t bit = uint64_t{1} << (node & 63);
        if ((words[idx] & bit) != 0) return false;
        words[idx] |= bit;
        return true;
    }
};

inline std::string_view keyword_text(uint8_t sub) { return sub == 0 ? "null" : (sub == 1 ? "true" : "false"); }

inline bool prop_fits_depth(const CompiledSchema& s, uint16_t val_node, uint8_t nesting) {
    return val_node < s.nodes.size() && static_cast<int>(nesting) + s.nodes[val_node].min_depth <= kMaxDepth;
}

inline uint16_t obj_key_stop(const SchemaNode& node, uint16_t from, bool& hit_required) {
    const size_t nprops = std::min<size_t>(node.props.size(), kMaxPropsPerObject);
    hit_required = false;
    for (size_t j = from; j < nprops; j++) {
        if (node.props[j].required) {
            hit_required = true;
            return static_cast<uint16_t>(j + 1);
        }
    }
    return static_cast<uint16_t>(nprops);
}

inline bool obj_has_reachable_prop(const CompiledSchema& s, const SchemaNode& node, uint16_t from, uint8_t nesting) {
    const size_t nprops = std::min<size_t>(node.props.size(), kMaxPropsPerObject);
    for (size_t j = from; j < nprops; j++) {
        if (prop_fits_depth(s, node.props[j].value_node, nesting)) return true;
        if (node.props[j].required) return false;
    }
    return prop_fits_depth(s, node.additional_node, nesting);
}

inline std::pair<uint16_t, uint16_t> narrow_enum(const std::vector<std::string>& lits, uint16_t lo, uint16_t hi,
                                                 uint16_t pos, uint8_t c) {
    while (lo < hi && lits[lo].size() <= pos) lo++;
    if (lo >= hi) return {0, 0};
    const auto beg = lits.begin() + lo, end = lits.begin() + hi;
    const auto cmp_lo = [pos](const std::string& s, uint8_t b) { return static_cast<uint8_t>(s[pos]) < b; };
    const auto cmp_hi = [pos](uint8_t b, const std::string& s) { return b < static_cast<uint8_t>(s[pos]); };
    const auto nlo = std::lower_bound(beg, end, c, cmp_lo);
    const auto nhi = std::upper_bound(nlo, end, c, cmp_hi);
    return {static_cast<uint16_t>(nlo - lits.begin()), static_cast<uint16_t>(nhi - lits.begin())};
}

inline std::pair<uint16_t, uint16_t> narrow_obj_keys(const CompiledSchema& s, const SchemaNode& node, const Frame& f,
                                                     uint8_t nesting, uint8_t c) {
    const auto& props = node.props;
    uint16_t lo = f.a;
    uint16_t hi = static_cast<uint16_t>(std::min<size_t>(f.b, props.size()));
    while (lo < hi && props[lo].key_lit.size() <= f.pos) lo++;
    if (lo >= hi) return {0, 0};
    const auto beg = props.begin() + lo, end = props.begin() + hi;
    const auto cmp_lo = [pos = f.pos](const PropSpec& p, uint8_t b) {
        return p.key_lit.size() <= pos || static_cast<uint8_t>(p.key_lit[pos]) < b;
    };
    const auto cmp_hi = [pos = f.pos](uint8_t b, const PropSpec& p) {
        return p.key_lit.size() > pos && b < static_cast<uint8_t>(p.key_lit[pos]);
    };
    uint16_t nlo = static_cast<uint16_t>(std::lower_bound(beg, end, c, cmp_lo) - props.begin());
    uint16_t nhi = static_cast<uint16_t>(std::upper_bound(props.begin() + nlo, end, c, cmp_hi) - props.begin());
    while (nlo < nhi && !prop_fits_depth(s, props[nlo].value_node, nesting)) nlo++;
    while (nlo < nhi && !prop_fits_depth(s, props[nhi - 1].value_node, nesting)) nhi--;
    return {nlo, nhi};
}

inline bool obj_can_close(const SchemaNode& node, uint16_t from) {
    for (size_t j = from; j < node.props.size(); j++)
        if (node.props[j].required) return false;
    return true;
}

inline bool can_pop(const CompiledSchema& s, const Frame& f) {
    if (f.phase == kNumZero || f.phase == kNumIntDigits || f.phase == kNumFracDigits || f.phase == kNumExpDigits)
        return true;
    if (f.phase == kEnumMatch) {
        if (f.node >= s.nodes.size()) return false;
        const auto& lits = s.nodes[f.node].literals;
        return f.a < lits.size() && lits[f.a].size() == f.pos;
    }
    return false;
}

bool utf8_step(uint8_t state, uint8_t c, uint8_t& next);
bool is_pure_string_piece(std::string_view piece);
bool has_plain_str_body(const std::vector<Branch>& branches);
void step_branches(const CompiledSchema& s, const std::vector<Branch>& in, uint8_t c, std::vector<Branch>& out);

}  // namespace tona::server::schema::detail
