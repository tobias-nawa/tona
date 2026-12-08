// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Regression tests for JSON Schema compiler recursion depth bounds and iterative cycle detection.
#include <stdexcept>
#include <string>

#include "server/schema/json_schema.h"
#include "testing/test_support.h"

using tona::server::schema::compile_json_schema;
using tona::server::schema::json;
using tona::server::schema::JsonSchemaConstrainer;
using tona::server::schema::kMaxDepth;

namespace {

std::string compile_error(const json& schema) {
    try {
        compile_json_schema(schema);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return {};
}

void test_deep_items_rejected() {
    json s = {{"type", "integer"}};
    for (int i = 0; i < 2000; i++) s = {{"type", "array"}, {"items", std::move(s)}};
    const std::string err = compile_error(s);
    EXPECT(!err.empty() && err.contains("compile depth"));
}

void test_deep_anyof_and_cycle_rejected() {
    json s = {{"type", "string"}};
    for (int i = 0; i < 2000; i++) s = {{"anyOf", json::array({std::move(s)})}};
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
    for (int i = 0; i < 2000; i++) props = {{"type", "object"}, {"properties", {{"a", std::move(props)}}}};
    EXPECT(!compile_error(props).empty());

    json add = {{"type", "null"}};
    for (int i = 0; i < 2000; i++) add = {{"type", "object"}, {"additionalProperties", std::move(add)}};
    EXPECT(!compile_error(add).empty());
}

void test_deep_ref_chains_safe() {
    // Direct 2,000-hop $ref chain hits the compile depth guard.
    json defs = json::object();
    for (int i = 0; i < 1999; i++) defs["D" + std::to_string(i)] = {{"$ref", "#/$defs/D" + std::to_string(i + 1)}};
    defs["D1999"] = {{"type", "string"}};
    const json direct = {{"$defs", defs}, {"$ref", "#/$defs/D0"}};
    const std::string err = compile_error(direct);
    EXPECT(!err.empty() && err.contains("compile depth"));

    // Staged $ref chain cached in 20-hop chunks builds a 2,000-node AnyOf graph without exceeding compile depth;
    // iterative check_anyof_cycles must traverse it cleanly without stack overflow.
    json alts = json::array();
    for (int i = 1980; i >= 0; i -= 20) alts.push_back({{"$ref", "#/$defs/D" + std::to_string(i)}});
    const json staged = {{"$defs", std::move(defs)}, {"anyOf", std::move(alts)}};
    const auto cs = compile_json_schema(staged);
    JsonSchemaConstrainer c(cs);
    EXPECT(c.advance(R"("ok")") && c.is_complete());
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
        test_deep_items_rejected();
        test_deep_anyof_and_cycle_rejected();
        test_deep_properties_and_additional_rejected();
        test_deep_ref_chains_safe();
        test_valid_depth_up_to_max_still_compiles();
    });
}
