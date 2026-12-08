// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Regression tests for raw JSON nesting-depth guard, schema compiler recursion bounds, and iterative cycle detection.
#include <stdexcept>
#include <string>

#include "server/schema/json_schema.h"
#include "testing/test_support.h"

using tona::server::schema::check_json_depth;
using tona::server::schema::compile_json_schema;
using tona::server::schema::json;
using tona::server::schema::JsonSchemaConstrainer;
using tona::server::schema::kMaxDepth;
using tona::server::schema::kMaxJsonNestingDepth;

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
    sample += "1";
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

}  // namespace

int main() {
    return tona::test::run("test_json_schema_limits", [] {
        test_raw_json_depth_guard();
        test_deep_items_rejected();
        test_deep_anyof_and_cycle_rejected();
        test_deep_properties_and_additional_rejected();
        test_deep_ref_chains_safe();
        test_valid_depth_up_to_max_still_compiles();
    });
}
