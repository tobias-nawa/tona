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
    kObjAddKey,
    kObjAddKeyEsc,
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
    return s.any_string_node < s.nodes.size() && prop_fits_depth(s, node.additional_node, nesting);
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

// Keys are in declared order, so the keys that share the bytes read so far are not next to each other. [lo, hi) holds
// them and may hold others in between; props[lo] is the first of them, so its first `pos` bytes are the bytes read.
// A key with `pos` bytes is complete only through its closing quote, so none is the prefix of another.
inline bool key_continues(const std::vector<PropSpec>& props, size_t i, size_t ref, uint16_t pos, uint8_t c) {
    const std::string& k = props[i].key_lit;
    return k.size() > pos && static_cast<uint8_t>(k[pos]) == c && k.compare(0, pos, props[ref].key_lit, 0, pos) == 0;
}

// The first and one past the last key of [lo, hi) that goes on with `c` after the bytes read ({0, 0}: none)
inline std::pair<uint16_t, uint16_t> narrow_props_byte(const std::vector<PropSpec>& props, uint16_t lo, uint16_t hi,
                                                       uint16_t pos, uint8_t c) {
    hi = static_cast<uint16_t>(std::min<size_t>(hi, props.size()));
    if (lo >= hi) return {0, 0};
    uint16_t first = hi, last = lo;
    for (uint16_t i = lo; i < hi; i++) {
        if (!key_continues(props, i, lo, pos, c)) continue;
        if (first == hi) first = i;
        last = i;
    }
    if (first == hi) return {0, 0};
    return {first, static_cast<uint16_t>(last + 1)};
}

inline std::pair<uint16_t, uint16_t> narrow_obj_keys(const CompiledSchema& s, const SchemaNode& node, const Frame& f,
                                                     uint8_t nesting, uint8_t c) {
    auto [nlo, nhi] = narrow_props_byte(node.props, f.a, f.b, f.pos, c);
    while (nlo < nhi && !prop_fits_depth(s, node.props[nlo].value_node, nesting)) nlo++;
    while (nlo < nhi && !prop_fits_depth(s, node.props[nhi - 1].value_node, nesting)) nhi--;
    return {nlo, nhi};
}

inline bool add_key_exact_match(const std::vector<PropSpec>& props, uint16_t lo, uint16_t hi, uint16_t pos) {
    const auto [nlo, nhi] = narrow_props_byte(props, lo, hi, pos, '"');
    return nlo < nhi;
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

inline bool utf8_lead(uint8_t c, uint8_t& next) {
    if (c < 0x20) return false;
    if (c < 0x80) return next = kUtf8Ready, true;
    if (c >= 0xC2 && c <= 0xDF) return next = kUtf8Cont1, true;
    if (c == 0xE0) return next = kUtf8E0, true;
    if ((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF) return next = kUtf8Cont2, true;
    if (c == 0xED) return next = kUtf8ED, true;
    if (c == 0xF0) return next = kUtf8F0, true;
    if (c >= 0xF1 && c <= 0xF3) return next = kUtf8Cont3, true;
    if (c == 0xF4) return next = kUtf8F4, true;
    return false;
}

inline bool utf8_cont(uint8_t state, uint8_t c, uint8_t& next) {
    if (state == kUtf8Cont1) return (c & 0xC0) == 0x80 ? (next = kUtf8Ready, true) : false;
    if (state == kUtf8Cont2) return (c & 0xC0) == 0x80 ? (next = kUtf8Cont1, true) : false;
    if (state == kUtf8Cont3) return (c & 0xC0) == 0x80 ? (next = kUtf8Cont2, true) : false;
    if (state == kUtf8E0) return c >= 0xA0 && c <= 0xBF ? (next = kUtf8Cont1, true) : false;
    if (state == kUtf8ED) return c >= 0x80 && c <= 0x9F ? (next = kUtf8Cont1, true) : false;
    if (state == kUtf8F0) return c >= 0x90 && c <= 0xBF ? (next = kUtf8Cont2, true) : false;
    if (state == kUtf8F4) return c >= 0x80 && c <= 0x8F ? (next = kUtf8Cont2, true) : false;
    return false;
}

inline bool utf8_step(uint8_t state, uint8_t c, uint8_t& next) {
    return state == kUtf8Ready ? utf8_lead(c, next) : utf8_cont(state, c, next);
}

inline bool is_pure_string_piece(std::string_view piece) {
    if (piece.empty()) return false;
    uint8_t st = kUtf8Ready;
    for (const char ch : piece) {
        const auto c = static_cast<uint8_t>(ch);
        if (st == kUtf8Ready && (c == '"' || c == '\\')) return false;
        if (!utf8_step(st, c, st)) return false;
    }
    return st == kUtf8Ready;
}

inline bool is_ws(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

inline bool is_hex(uint8_t c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }

inline bool is_branch_complete(const CompiledSchema& s, const Branch& br) {
    uint8_t i = br.depth;
    while (i > 0 && can_pop(s, br.frames[i - 1])) i--;
    return i == 0;
}

inline bool has_plain_str_body(const std::vector<Branch>& branches) {
    for (const Branch& br : branches)
        if (br.depth > 0) {
            const Frame& f = br.frames[br.depth - 1];
            if ((f.phase == kStrBody || f.phase == kObjAddKey) && f.sub == kUtf8Ready) return true;
        }
    return false;
}

void step_branches(const CompiledSchema& s, const std::vector<Branch>& in, uint8_t c, std::vector<Branch>& out);

}  // namespace tona::server::schema::detail
