// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Internal automaton helpers shared between schema_automaton.cpp and schema_mask.cpp.
#pragma once

#include <array>
#include <cstdint>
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
