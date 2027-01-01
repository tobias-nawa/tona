// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Regression tests for additionalProperties key exclusion (declared optional/required keys, prefixes, escapes, mask).
#pragma once

#include <algorithm>
#include <array>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "server/schema/json_schema_compile.h"
#include "testing/test_support.h"

namespace tona::test::schema_addprop {

using tona::server::schema::compile_json_schema;
using tona::server::schema::CompiledSchema;
using tona::server::schema::json;
using tona::server::schema::JsonSchemaConstrainer;
using tona::server::schema::VocabIndex;

inline bool accepts(const std::shared_ptr<const CompiledSchema>& cs, std::string_view text) {
    JsonSchemaConstrainer c(cs);
    return c.can_accept(text) && c.advance(text) && c.is_complete();
}

inline void verify_mask_matches_can_accept(const JsonSchemaConstrainer& c, const VocabIndex& vocab, int32_t eos_id) {
    std::vector<uint8_t> mask;
    c.compute_mask(vocab, mask);
    EXPECT(mask.size() == vocab.vocab_size());
    for (size_t id = 0; id < vocab.vocab_size(); id++) {
        const auto sid = static_cast<int32_t>(id);
        if (sid == eos_id) {
            EXPECT(mask[id] == (c.is_complete() ? 1 : 0));
            continue;
        }
        const std::string_view piece = vocab.text(sid);
        if (piece.empty()) continue;
        EXPECT(mask[id] == (c.can_accept(piece) ? 1 : 0));
    }
}

inline void test_optional_and_required_declared_keys() {
    // Omitted additionalProperties defaults to true, but must not bypass declared property schemas.
    const auto omitted = compile_json_schema(json::parse(R"({
        "type": "object",
        "properties": {"count": {"type": "integer"}}
    })"));
    EXPECT(accepts(omitted, R"({"count":42})"));
    EXPECT(accepts(omitted, R"({"other":"str"})"));
    EXPECT(accepts(omitted, R"({"count":1,"other":"str"})"));
    EXPECT(!accepts(omitted, R"({"count":"not_an_int"})"));
    EXPECT(!accepts(omitted, R"({"count":1,"count":"not_an_int"})"));
    EXPECT(!accepts(omitted, R"({"count":1,"count":2})"));

    // Typed additionalProperties must not bypass optional declared property schemas.
    const auto typed = compile_json_schema(json::parse(R"({
        "type": "object",
        "additionalProperties": {"type": "integer"},
        "properties": {
            "u": {"anyOf": [{"type": "object", "additionalProperties": false}, {"type": "null"}]}
        }
    })"));
    EXPECT(!accepts(typed, R"({"u":999})"));
    EXPECT(accepts(typed, R"({"u":null})"));
    EXPECT(accepts(typed, R"({"u":{}})"));
    EXPECT(accepts(typed, R"({"extra":999})"));
    EXPECT(accepts(typed, R"({"u":null,"extra":999})"));
    EXPECT(!accepts(typed, R"({"u":null,"u":999})"));

    // Required declared property cannot be duplicated via additionalProperties.
    const auto req = compile_json_schema(json::parse(R"({
        "type": "object",
        "required": ["count"],
        "properties": {"count": {"type": "integer"}}
    })"));
    EXPECT(accepts(req, R"({"count":1})"));
    EXPECT(accepts(req, R"({"count":1,"extra":"ok"})"));
    EXPECT(accepts(req, R"({"count":1,"counter":"ok"})"));
    EXPECT(!accepts(req, R"({"count":1,"count":"not_an_int"})"));
    EXPECT(!accepts(req, R"({"count":1,"count":2})"));
}

inline void test_prefix_superstring_and_sorting_edges() {
    // Declared "a" must be rejected by additionalProperties while "" and "ab" are accepted.
    const auto single = compile_json_schema(json::parse(R"({
        "type": "object",
        "additionalProperties": {"type": "string"},
        "properties": {"a": {"type": "integer"}}
    })"));
    EXPECT(accepts(single, R"({"a":1})"));
    EXPECT(!accepts(single, R"({"a":"bad"})"));
    EXPECT(accepts(single, R"({"ab":"ok"})"));
    EXPECT(accepts(single, R"({"":"ok"})"));
    EXPECT(accepts(single, R"({"a!":"ok"})"));
    EXPECT(accepts(single, R"({"a ":"ok"})"));

    // Declared order: "a" comes before "a " and "a!", though its key closes with '"' (0x22) after theirs (0x20, 0x21).
    const auto clustered = compile_json_schema(json::parse(R"({
        "type": "object",
        "additionalProperties": {"type": "string"},
        "properties": {
            "": {"type": "integer"},
            "a": {"type": "integer"},
            "a ": {"type": "integer"},
            "a!": {"type": "integer"},
            "ab": {"type": "integer"}
        }
    })"));
    EXPECT(!accepts(clustered, R"({"":"bad"})"));
    EXPECT(!accepts(clustered, R"({"a":"bad"})"));
    EXPECT(!accepts(clustered, R"({"a ":"bad"})"));
    EXPECT(!accepts(clustered, R"({"a!":"bad"})"));
    EXPECT(!accepts(clustered, R"({"ab":"bad"})"));
    EXPECT(accepts(clustered, R"({"":0,"a":3,"a ":1,"a!":2,"ab":4,"ac":"ok","a!!":"ok"})"));
    EXPECT(!accepts(clustered, R"({"a":3,"a":"bad"})"));
}

inline void test_escape_and_utf8_bypass_prevention() {
    const auto cs = compile_json_schema(json::parse(R"({
        "type": "object",
        "additionalProperties": {"type": "string"},
        "properties": {
            "a\"b": {"type": "integer"},
            "a/b": {"type": "integer"},
            "a\\b": {"type": "integer"},
            "a\nb": {"type": "integer"},
            "count": {"type": "integer"},
            "ä": {"type": "integer"}
        }
    })"));
    // Unicode escape bypass attempts rejected while matching declared prefixes.
    EXPECT(!accepts(cs, R"({"\u0063ount":"bad"})"));
    EXPECT(!accepts(cs, R"({"c\u006funt":"bad"})"));
    EXPECT(!accepts(cs, R"({"\u00e4":"bad"})"));
    // Unicode escape still works once key has diverged from every declared property.
    EXPECT(accepts(cs, R"({"x\u0063":"ok"})"));

    // Slash escape \/ decodes to '/' and must not bypass declared "a/b".
    EXPECT(!accepts(cs, R"({"a\/b":"bad"})"));
    EXPECT(accepts(cs, R"({"a\/c":"ok"})"));
    EXPECT(accepts(cs, R"({"a\/":"ok"})"));

    // Canonical escapes must not bypass declared keys with quotes, backslashes, or newlines.
    EXPECT(!accepts(cs, R"({"a\"b":"bad"})"));
    EXPECT(!accepts(cs, R"({"a\\b":"bad"})"));
    EXPECT(!accepts(cs, R"({"a\nb":"bad"})"));
    EXPECT(accepts(cs, R"({"a\"c":"ok","a\\c":"ok","a\nc":"ok","a\"":"ok"})"));
    EXPECT(accepts(cs, R"({"a\"b":2,"a/b":1,"a\\b":3,"a\nb":4,"count":5,"ä":6})"));

    // UTF-8 multi-byte declared key rejected by additionalProperties, sibling/superstring UTF-8 keys accepted.
    EXPECT(!accepts(cs, R"({"ä":"bad"})"));
    EXPECT(accepts(cs, R"({"ö":"ok","äb":"ok","€":"ok"})"));
    JsonSchemaConstrainer split(cs);
    EXPECT(split.advance("{\"count\":1,\"\xC3"));
    EXPECT(!split.can_accept("\""));
    EXPECT(split.can_accept("\xA4\":1}"));
    EXPECT(!split.can_accept("\xA4\":\"bad\"}"));
    EXPECT(split.can_accept("\xB6\":\"ok\"}"));
    EXPECT(split.can_accept("\xA4x\":\"ok\"}"));

    // Once "ä" has already been emitted, it cannot be repeated via additionalProperties even across split UTF-8 chunks.
    JsonSchemaConstrainer split_dup(cs);
    EXPECT(split_dup.advance("{\"ä\":1,\"\xC3"));
    EXPECT(!split_dup.can_accept("\""));
    EXPECT(!split_dup.can_accept("\xA4\""));
    EXPECT(split_dup.can_accept("\xB6\":\"ok\"}"));
    EXPECT(split_dup.can_accept("\xA4x\":\"ok\"}"));
}

inline int32_t pick_close_token(const VocabIndex& vocab, const std::vector<int32_t>& allowed, std::mt19937_64& rng) {
    // Inside a string key/value, close '"' before structural '}'; if '"' is blocked on a declared key, emit 'x' first.
    const bool in_str = std::any_of(allowed.begin(), allowed.end(), [&](int32_t id) { return vocab.text(id) == "x"; });
    const std::array<std::string_view, 7> prefs =
        in_str ? std::array<std::string_view, 7>{"\"", "x", "}", ":", "0", "count", "n"}
               : std::array<std::string_view, 7>{"}", ":", "0", "\"", "count", "x", "n"};
    for (const std::string_view want : prefs)
        for (const int32_t id : allowed)
            if (vocab.text(id) == want) return id;
    return allowed[rng() % allowed.size()];
}

inline void verify_addprop_parsed(const json& parsed) {
    EXPECT(parsed.is_object() && parsed.at("count").is_number_integer());
    for (auto it = parsed.begin(); it != parsed.end(); ++it) {
        const std::string& k = it.key();
        if (k == "a" || k == "a/b" || k == "count" || k == "ä")
            EXPECT(it.value().is_number_integer());
        else
            EXPECT(it.value().is_string());
    }
}

inline void run_addprop_liveness_trial(const std::shared_ptr<const CompiledSchema>& cs, const VocabIndex& vocab,
                                       int32_t eos_id, std::mt19937_64& rng) {
    std::vector<uint8_t> mask;
    std::vector<int32_t> allowed;
    JsonSchemaConstrainer c(cs);
    std::string generated;
    bool hit_eos = false;
    for (int step = 0; step < 300; step++) {
        c.compute_mask(vocab, mask);
        EXPECT(c.is_complete() || c.can_continue());
        allowed.clear();
        for (size_t i = 0; i < mask.size(); i++)
            if (mask[i] != 0) allowed.push_back(static_cast<int32_t>(i));
        EXPECT(!allowed.empty());
        if (step >= 40 && mask[static_cast<size_t>(eos_id)] != 0) {
            hit_eos = true;
            break;
        }
        const int32_t pick = step < 40 ? allowed[rng() % allowed.size()] : pick_close_token(vocab, allowed, rng);
        if (pick == eos_id) {
            hit_eos = true;
            break;
        }
        const std::string_view piece = vocab.text(pick);
        EXPECT(c.can_accept(piece) && c.advance(piece));
        generated.append(piece);
    }
    EXPECT(hit_eos && c.is_complete());
    verify_addprop_parsed(json::parse(generated));
}

inline void test_mask_parity_and_liveness() {
    const auto cs = compile_json_schema(json::parse(R"({
        "type": "object",
        "additionalProperties": {"type": "string"},
        "required": ["count"],
        "properties": {
            "a": {"type": "integer"},
            "a/b": {"type": "integer"},
            "count": {"type": "integer"},
            "ä": {"type": "integer"}
        }
    })"));
    std::vector<std::string> pieces;
    for (int ch = 0x20; ch < 0x7F; ch++) pieces.emplace_back(1, static_cast<char>(ch));
    for (const char* s : {R"("count":)", R"(ount")", "ount", R"(":)", R"(er":)", R"(\u0063)", R"(\/b")", R"(\/c")",
                          R"(\")", R"(\n)", "extra", "ä", "ö", "\xC3", "\xA4", "\xB6"})
        pieces.emplace_back(s);
    const auto eos_id = static_cast<int32_t>(pieces.size());
    pieces.emplace_back("<eos>");
    const VocabIndex vocab = VocabIndex::from_pieces(pieces, {eos_id});

    // Check mask bit-exact parity at every critical prefix state.
    static constexpr std::array<std::string_view, 10> kPrefixes = {
        "{",
        R"({"count":1,")",
        R"({"count":1,"c)",
        R"({"count":1,"count)",
        R"({"count":1,"counte)",
        R"({"count":1,"a)",
        R"({"count":1,"a\)",
        R"({"count":1,"a\/)",
        R"({"count":1,"a\/b)",
        "{\"count\":1,\"\xC3",
    };
    for (const std::string_view prefix : kPrefixes) {
        JsonSchemaConstrainer c(cs);
        EXPECT(c.advance(prefix));
        verify_mask_matches_can_accept(c, vocab, eos_id);
        EXPECT(c.can_continue());
    }

    // Deterministic liveness walk with random token picks under overlapping declared + additional keys.
    std::mt19937_64 rng(30012026);
    for (int trial = 0; trial < 12; trial++) run_addprop_liveness_trial(cs, vocab, eos_id, rng);
}

inline void run_all() {
    test_optional_and_required_declared_keys();
    test_prefix_superstring_and_sorting_edges();
    test_escape_and_utf8_bypass_prevention();
    test_mask_parity_and_liveness();
}

}  // namespace tona::test::schema_addprop
