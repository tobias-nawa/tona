// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Regression tests for raw JSON nesting-depth guard, schema compiler recursion bounds, and iterative cycle detection.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "server/schema/json_schema_compile.h"
#include "server/tests/schema/json_schema_addprop_tests.h"
#include "testing/sanitizer.h"
#include "testing/test_support.h"

using tona::server::schema::check_json_depth;
using tona::server::schema::compile_json_schema;
using tona::server::schema::CompiledSchema;
using tona::server::schema::json;
using tona::server::schema::JsonSchemaConstrainer;
using tona::server::schema::kMaxDepth;
using tona::server::schema::kMaxJsonNestingDepth;
using tona::server::schema::kNoNode;
using tona::server::schema::NodeKind;
using tona::server::schema::SchemaNode;
using tona::server::schema::VocabIndex;

namespace {

// Exceeds kMaxCompileDepth (32) while keeping nlohmann::json object depth small enough for Windows's 1 MiB stack.
constexpr int kDeepCompileLevels = 40;

std::string compile_error(const json& schema) {
    try {
        compile_json_schema(schema);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return {};
}

std::string make_nested_raw(const std::string& open, const std::string& leaf, const std::string& close, int depth) {
    std::string out;
    out.reserve(static_cast<size_t>(depth) * (open.size() + close.size()) + leaf.size());
    for (int i = 0; i < depth; i++) out += open;
    out += leaf;
    for (int i = 0; i < depth; i++) out += close;
    return out;
}

void test_raw_json_depth_guard() {
    // Raw 2,000-level JSON strings are rejected iteratively before nlohmann::json::parse (safe on 1 MiB stacks).
    const std::string deep_items = make_nested_raw(R"({"type":"array","items":)", R"({"type":"integer"})", "}", 2000);
    EXPECT(!check_json_depth(deep_items));

    const std::string deep_anyof = make_nested_raw(R"({"anyOf":[)", R"({"type":"string"})", "]}", 2000);
    EXPECT(!check_json_depth(deep_anyof));

    const std::string deep_arrays = std::string(2000, '[') + std::string(2000, ']');
    EXPECT(!check_json_depth(deep_arrays));

    // Exact boundary at kMaxJsonNestingDepth (64): 64 passes, 65 fails.
    const std::string at_limit = std::string(static_cast<size_t>(kMaxJsonNestingDepth), '[') +
                                 std::string(static_cast<size_t>(kMaxJsonNestingDepth), ']');
    const std::string over_limit = std::string(static_cast<size_t>(kMaxJsonNestingDepth + 1), '[') +
                                   std::string(static_cast<size_t>(kMaxJsonNestingDepth + 1), ']');
    EXPECT(check_json_depth(at_limit));
    EXPECT(!check_json_depth(over_limit));

    // Braces and escaped quotes/backslashes inside JSON strings must not count toward nesting depth.
    std::string quoted = R"({"text":")";
    for (int i = 0; i < 2000; i++) quoted += R"({[\"\\)";
    quoted += R"("})";
    EXPECT(check_json_depth(quoted));
}

void test_deep_items_rejected() {
    json s = {{"type", "integer"}};
    for (int i = 0; i < kDeepCompileLevels; i++) s = {{"type", "array"}, {"items", std::move(s)}};
    const std::string err = compile_error(s);
    EXPECT(!err.empty() && err.contains("compile depth"));
}

void test_deep_anyof_and_cycle_rejected() {
    json s = {{"type", "string"}};
    for (int i = 0; i < kDeepCompileLevels; i++) s = {{"anyOf", json::array({std::move(s)})}};
    const std::string err = compile_error(s);
    EXPECT(!err.empty() && err.contains("compile depth"));

    // Indirect cyclic anyOf via $defs must fail cleanly as a cycle.
    const json cyclic = json::parse(R"({
        "$defs": {
            "A": {"anyOf": [{"$ref": "#/$defs/B"}]},
            "B": {"anyOf": [{"$ref": "#/$defs/A"}]}
        },
        "$ref": "#/$defs/A"
    })");
    const std::string cyc_err = compile_error(cyclic);
    EXPECT(!cyc_err.empty() && cyc_err.contains("cyclic"));
}

void test_deep_properties_and_additional_rejected() {
    json props = {{"type", "boolean"}};
    for (int i = 0; i < kDeepCompileLevels; i++)
        props = {{"type", "object"}, {"properties", {{"a", std::move(props)}}}};
    EXPECT(!compile_error(props).empty());

    json add = {{"type", "null"}};
    for (int i = 0; i < kDeepCompileLevels; i++) add = {{"type", "object"}, {"additionalProperties", std::move(add)}};
    EXPECT(!compile_error(add).empty());
}

void test_deep_ref_chains_safe() {
    // Direct 2,000-hop $ref chain (flat JSON object depth 3) hits the compile depth guard.
    json defs = json::object();
    for (int i = 0; i < 1999; i++) defs["D" + std::to_string(i)] = {{"$ref", "#/$defs/D" + std::to_string(i + 1)}};
    defs["D1999"] = {{"type", "string"}};
    const json direct = {{"$defs", defs}, {"$ref", "#/$defs/D0"}};
    const std::string err = compile_error(direct);
    EXPECT(!err.empty() && err.contains("compile depth"));

    // Staged $ref chain cached in 20-hop chunks bypasses per-call compile depth during resolution; iterative
    // check_anyof_cycles must reject the resulting 2,000-hop AnyOf chain cleanly without stack overflow.
    json alts = json::array();
    for (int i = 1980; i >= 0; i -= 20) alts.push_back({{"$ref", "#/$defs/D" + std::to_string(i)}});
    const json staged = {{"$defs", std::move(defs)}, {"anyOf", std::move(alts)}};
    const std::string staged_err = compile_error(staged);
    EXPECT(!staged_err.empty() && staged_err.contains("compile depth"));
}

void test_valid_depth_up_to_max_still_compiles() {
    json s = {{"type", "integer"}};
    std::string sample;
    for (int i = 0; i < kMaxDepth; i++) {
        s = {{"type", "object"}, {"additionalProperties", false}, {"required", {"a"}}, {"properties", {{"a", s}}}};
        sample += R"({"a":)";
    }
    sample += '1';
    sample.append(static_cast<size_t>(kMaxDepth), '}');
    const auto cs = compile_json_schema(s);
    JsonSchemaConstrainer c(cs);
    EXPECT(c.advance(sample) && c.is_complete());

    // One level deeper still fails at kMaxDepth (16).
    const json too_deep = {{"type", "object"},
                           {"additionalProperties", false},
                           {"required", {"a"}},
                           {"properties", {{"a", std::move(s)}}}};
    const std::string err = compile_error(too_deep);
    EXPECT(!err.empty() && err.contains("16"));
}

void test_anyof_ref_dag_no_exponential_blowup() {
    json defs = json::object();
    defs["d0"] = {{"type", "string"}};
    for (int i = 1; i <= 14; i++) {
        json alts = json::array();
        for (int k = 0; k < 10; k++) alts.push_back({{"$ref", "#/$defs/d" + std::to_string(i - 1)}});
        defs["d" + std::to_string(i)] = {{"anyOf", std::move(alts)}};
    }
    const json dag = {{"$defs", std::move(defs)}, {"$ref", "#/$defs/d14"}};
    const VocabIndex vocab = VocabIndex::from_pieces({"\"", "a", "1", "{", "<eos>"}, {4});
    std::vector<uint8_t> mask;

    const auto t0 = std::chrono::steady_clock::now();
    const auto cs = compile_json_schema(dag);
    JsonSchemaConstrainer c(cs);
    EXPECT(c.can_accept("\"hello\""));
    EXPECT(!c.can_accept("123"));
    c.compute_mask(vocab, mask);
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT(!tona::test::kOptimizedBuild || ms < 50 * tona::test::kTimeFactor);
    EXPECT(mask[0] == 1 && mask[2] == 0);

    // Also verify runtime visited-set guard on an unflattened 14-level 10-way AnyOf DAG.
    auto raw = std::make_shared<CompiledSchema>();
    raw->nodes.resize(16);
    raw->nodes[0].kind = NodeKind::String;
    for (uint16_t i = 1; i <= 14; i++) {
        raw->nodes[i].kind = NodeKind::AnyOf;
        raw->nodes[i].alts.assign(10, static_cast<uint16_t>(i - 1));
    }
    raw->root = 14;
    const auto t1 = std::chrono::steady_clock::now();
    JsonSchemaConstrainer c_raw(raw);
    EXPECT(c_raw.can_accept("\"ok\""));
    EXPECT(!c_raw.can_accept("42"));
    c_raw.compute_mask(vocab, mask);
    const auto raw_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t1).count();
    EXPECT(!tona::test::kOptimizedBuild || raw_ms < 50 * tona::test::kTimeFactor);
}

void test_schema_size_and_uint16_overflow_caps() {
    // props.size() >= 65535 (or > kMaxPropsPerObject) must be rejected before uint16_t kAddProp collision.
    {
        json props = json::object();
        for (int i = 0; i < 65536; i++) props["k" + std::to_string(i)] = {{"type", "null"}};
        const json big_obj = {{"type", "object"}, {"additionalProperties", false}, {"properties", std::move(props)}};
        EXPECT(!compile_error(big_obj).empty());
    }
    // literals.size() >= 65536 must be rejected before uint16_t truncation in narrow_enum.
    {
        json vals = json::array();
        for (int i = 0; i < 65536; i++) vals.push_back(i);
        const json big_enum = {{"enum", std::move(vals)}};
        EXPECT(!compile_error(big_enum).empty());
    }
    // key_lit.size() >= 65536 and enum literal >= 65536 must be rejected before uint16_t Frame::pos overflow.
    {
        const std::string huge_key(65540, 'a');
        const json huge_prop = {{"type", "object"}, {"properties", {{huge_key, {{"type", "null"}}}}}};
        EXPECT(!compile_error(huge_prop).empty());

        const json huge_lit = {{"enum", json::array({huge_key})}};
        EXPECT(!compile_error(huge_lit).empty());
    }
    // Defensive automaton bounds check on an artificially corrupted CompiledSchema with OOB node id 0xFFFF.
    {
        auto bad = std::make_shared<CompiledSchema>();
        SchemaNode obj;
        obj.kind = NodeKind::Object;
        obj.additional_node = kNoNode;
        obj.props.push_back({"\"a\"", kNoNode, false});
        bad->nodes.push_back(std::move(obj));
        bad->root = 0;
        JsonSchemaConstrainer c(bad);
        EXPECT(!c.can_accept(R"({"a":1})"));
        const VocabIndex vocab = VocabIndex::from_pieces({"{", "\"", "a", ":", "1", "}"}, {});
        std::vector<uint8_t> mask;
        c.compute_mask(vocab, mask);
    }
}

VocabIndex make_liveness_vocab(int32_t& eos_id) {
    std::vector<std::string> pieces;
    for (int c = 0x20; c < 0x7F; c++) pieces.emplace_back(1, static_cast<char>(c));
    pieces.emplace_back("\n");
    pieces.emplace_back("\t");
    for (const char* s : {R"({")", R"(":)", R"(",)", R"("})", "{}", "[]", "true", "false", "null", "z_required",
                          "zz_extra", "child", "next", "deep", "ä", "€"})
        pieces.emplace_back(s);
    eos_id = static_cast<int32_t>(pieces.size());
    pieces.emplace_back("<eos>");
    return VocabIndex::from_pieces(pieces, {eos_id});
}

int32_t pick_liveness_token(const VocabIndex& vocab, const std::vector<int32_t>& allowed, bool push_mode,
                            std::mt19937_64& rng) {
    if (push_mode) {
        for (const int32_t id : allowed) {
            const std::string_view p = vocab.text(id);
            if ((p == "{" || p == "[" || p == "," || p == "\"") && rng() % 3 != 0) return id;
        }
        return allowed[rng() % allowed.size()];
    }
    const bool in_text = std::any_of(allowed.begin(), allowed.end(), [&](int32_t id) { return vocab.text(id) == "a"; });
    const std::array<std::string_view, 9> prefs =
        in_text ? std::array<std::string_view, 9>{"\"", "z_required", "}", "]", ":", "0", "null", "{}", "[]"}
                : std::array<std::string_view, 9>{"}", "]", ":", "0", "null", "{}", "[]", "\"", "z_required"};
    for (const std::string_view want : prefs)
        for (const int32_t id : allowed)
            if (vocab.text(id) == want) return id;
    return allowed[rng() % allowed.size()];
}

void run_liveness_walk(const VocabIndex& vocab, int32_t eos_id, const std::shared_ptr<const CompiledSchema>& cs,
                       uint64_t seed, int push_steps) {
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> mask;
    std::vector<int32_t> allowed;
    JsonSchemaConstrainer c(cs);
    std::string generated;
    bool hit_eos = false;
    for (int step = 0; step < 400; step++) {
        c.compute_mask(vocab, mask);
        EXPECT(mask[static_cast<size_t>(eos_id)] == (c.is_complete() ? 1 : 0));
        EXPECT(c.is_complete() || c.can_continue());
        allowed.clear();
        for (size_t i = 0; i < mask.size(); i++)
            if (mask[i] != 0) allowed.push_back(static_cast<int32_t>(i));
        EXPECT(!allowed.empty());
        if (step >= push_steps && mask[static_cast<size_t>(eos_id)] != 0) {
            hit_eos = true;
            break;
        }
        const int32_t pick = pick_liveness_token(vocab, allowed, step < push_steps, rng);
        if (pick == eos_id) {
            hit_eos = true;
            break;
        }
        const std::string_view piece = vocab.text(pick);
        EXPECT(c.can_accept(piece) && c.advance(piece));
        generated.append(piece);
    }
    EXPECT(hit_eos && c.is_complete());
    const json parsed = json::parse(generated);
    EXPECT(!parsed.is_discarded());
}

void test_depth_liveness_optional_props_and_containers() {
    // Recursive optional object: at nesting kMaxDepth, "child" must not be offered and only '}' closes cleanly.
    const auto rec_obj = compile_json_schema(json::parse(R"({
        "$defs": {
            "Node": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"$ref": "#/$defs/Node"},
                    "c": {"type": "integer"}
                }
            }
        },
        "$ref": "#/$defs/Node"
    })"));
    std::string prefix;
    for (int i = 1; i < kMaxDepth; i++) prefix += R"({"b":)";
    prefix += '{';
    JsonSchemaConstrainer at_max(rec_obj);
    EXPECT(at_max.advance(prefix));
    EXPECT(at_max.can_accept(R"("a":1,"c":2})"));
    EXPECT(!at_max.can_accept(R"("b")"));
    EXPECT(at_max.advance(R"("a":1)"));
    EXPECT(at_max.can_accept(R"(,"c":2})"));
    EXPECT(!at_max.can_accept(R"(,"b")"));
    EXPECT(at_max.advance(R"(,"c":2)"));
    EXPECT(!at_max.can_accept(","));
    EXPECT(at_max.advance("}"));

    // additionalProperties requiring nesting >= 1 must also be blocked at nesting kMaxDepth.
    const auto rec_add = compile_json_schema(json::parse(R"({
        "$defs": {"N": {"type": "object", "additionalProperties": {"$ref": "#/$defs/N"}}},
        "$ref": "#/$defs/N"
    })"));
    std::string add_prefix;
    for (int i = 1; i < kMaxDepth; i++) add_prefix += R"({"k":)";
    add_prefix += '{';
    JsonSchemaConstrainer add_c(rec_add);
    EXPECT(add_c.advance(add_prefix));
    EXPECT(!add_c.can_accept("\""));
    EXPECT(add_c.can_accept("}"));

    // Array of nested objects: at nesting kMaxDepth, items cannot open; only ']' is accepted.
    const auto rec_arr = compile_json_schema(json::parse(R"({
        "$defs": {"A": {"type": "array", "items": {"$ref": "#/$defs/A"}}},
        "$ref": "#/$defs/A"
    })"));
    JsonSchemaConstrainer arr_c(rec_arr);
    EXPECT(arr_c.advance(std::string(static_cast<size_t>(kMaxDepth), '[')));
    EXPECT(!arr_c.can_accept("["));
    EXPECT(arr_c.advance(std::string(static_cast<size_t>(kMaxDepth), ']')) && arr_c.is_complete());

    // Optional property with ungrounded cycle (min_depth = inf) must never be offered or dead-end.
    const auto opt_inf = compile_json_schema(json::parse(R"({
        "$defs": {"Inf": {"type": "object", "required": ["x"], "properties": {"x": {"$ref": "#/$defs/Inf"}}}},
        "type": "object",
        "additionalProperties": false,
        "properties": {"bad": {"$ref": "#/$defs/Inf"}, "ok": {"type": "integer"}}
    })"));
    JsonSchemaConstrainer inf_c(opt_inf);
    EXPECT(inf_c.advance("{"));
    EXPECT(!inf_c.can_accept(R"("bad")"));
    EXPECT(inf_c.advance(R"("ok":1})"));
    EXPECT(inf_c.is_complete());
}

void test_many_optional_props_before_required_and_additional() {
    json props = json::object();
    for (int i = 0; i < 70; i++) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "opt_%02d", i);
        props[buf] = {{"type", "integer"}};
    }

    // 70 optional properties alphabetically before required "z_required".
    json req_schema = {{"type", "object"},
                       {"additionalProperties", false},
                       {"required", json::array({"z_required"})},
                       {"properties", props}};
    req_schema["properties"]["z_required"] = {{"type", "integer"}};
    const auto req_cs = compile_json_schema(req_schema);
    {
        JsonSchemaConstrainer c(req_cs);
        EXPECT(c.can_accept(R"({"z_required":1})"));
        EXPECT(c.advance(R"({"z_required":1})"));
        EXPECT(c.is_complete());
    }

    // Full masked generation with 70 optional properties before required "z_required".
    int32_t eos_id = -1;
    const VocabIndex vocab = make_liveness_vocab(eos_id);
    run_liveness_walk(vocab, eos_id, req_cs, 101, 20);

    // 70 optional properties + additionalProperties: true.
    const json add_schema = {{"type", "object"}, {"additionalProperties", true}, {"properties", props}};
    const auto add_cs = compile_json_schema(add_schema);
    {
        JsonSchemaConstrainer c(add_cs);
        EXPECT(c.can_accept(R"({"zz_extra":1})"));
        EXPECT(c.advance(R"({"zz_extra":1})"));
        EXPECT(c.is_complete());
    }
    run_liveness_walk(vocab, eos_id, add_cs, 202, 20);

    // Escaped quotes, backslashes, newlines, empty key, punctuation ordering ("a!" vs "a"), and UTF-8 keys.
    const auto special_cs = compile_json_schema(json::parse(R"({
        "type": "object",
        "additionalProperties": false,
        "required": ["a\"b", "ä"],
        "properties": {
            "": {"type": "integer"},
            "a": {"type": "integer"},
            "a!": {"type": "integer"},
            "a\"b": {"type": "integer"},
            "a\\b": {"type": "integer"},
            "a\nb": {"type": "integer"},
            "ä": {"type": "integer"}
        }
    })"));
    JsonSchemaConstrainer sp(special_cs);
    EXPECT(sp.advance(R"({"":0,"a":2,"a!":1,"a\"b":3,"a\\b":4,"a\nb":5,"ä":6})"));
    EXPECT(sp.is_complete());
}

void test_deterministic_liveness_fuzz() {
    int32_t eos_id = -1;
    const VocabIndex vocab = make_liveness_vocab(eos_id);
    const std::vector<std::shared_ptr<const CompiledSchema>> schemas = {
        compile_json_schema(json::parse(R"({
            "$defs": {"N": {"type": "object", "additionalProperties": false, "properties": {"child": {"$ref": "#/$defs/N"}}}},
            "$ref": "#/$defs/N"
        })")),
        compile_json_schema(json::parse(R"({
            "$defs": {
                "N": {
                    "type": "object",
                    "additionalProperties": {"$ref": "#/$defs/N"},
                    "properties": {
                        "a": {"type": "integer"},
                        "deep": {"type": "object", "additionalProperties": false, "required": ["x"],
                                 "properties": {"x": {"$ref": "#/$defs/N"}}},
                        "next": {"$ref": "#/$defs/N"}
                    }
                }
            },
            "$ref": "#/$defs/N"
        })")),
        compile_json_schema(json::parse(R"({
            "$defs": {"A": {"type": "array", "items": {"$ref": "#/$defs/A"}}},
            "$ref": "#/$defs/A"
        })")),
        compile_json_schema(json::parse(R"({
            "$defs": {
                "E": {
                    "anyOf": [
                        {"type": "integer"},
                        {"type": "array", "items": {"$ref": "#/$defs/E"}},
                        {"type": "object", "additionalProperties": {"$ref": "#/$defs/E"},
                         "properties": {"next": {"$ref": "#/$defs/E"}}}
                    ]
                }
            },
            "$ref": "#/$defs/E"
        })")),
    };
    for (size_t i = 0; i < schemas.size(); i++) {
        for (uint64_t trial = 0; trial < 6; trial++)
            run_liveness_walk(vocab, eos_id, schemas[i], 1000 + i * 100 + trial, 120);
    }
}

}  // namespace

int main() {
    return tona::test::run("test_json_schema_limits", [] {
        test_raw_json_depth_guard();
        test_deep_items_rejected();
        test_deep_anyof_and_cycle_rejected();
        test_deep_properties_and_additional_rejected();
        test_deep_ref_chains_safe();
        test_valid_depth_up_to_max_still_compiles();
        test_anyof_ref_dag_no_exponential_blowup();
        test_schema_size_and_uint16_overflow_caps();
        test_depth_liveness_optional_props_and_containers();
        test_many_optional_props_before_required_and_additional();
        test_deterministic_liveness_fuzz();
        tona::test::schema_addprop::run_all();
    });
}
