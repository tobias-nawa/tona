// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The keys of an answer follow the order the schema declares its properties in, not the alphabet.
#include <string>
#include <vector>

#include "server/schema/json_schema_compile.h"
#include "testing/test_support.h"

using tona::server::schema::compile_json_schema;
using tona::server::schema::CompiledSchema;
using tona::server::schema::json;
using tona::server::schema::JsonSchemaConstrainer;

namespace {

json J(const char* text) { return json::parse(text); }

bool accepts_complete(const std::shared_ptr<const CompiledSchema>& cs, const std::vector<std::string>& chunks) {
    JsonSchemaConstrainer c(cs);
    for (const std::string& s : chunks) {
        if (!c.can_accept(s) || !c.advance(s)) return false;
    }
    return c.is_complete();
}

// A schema that asks for "reasoning" before
// "answer" gets the reasoning first (the model thinks, then answers), as other servers do
void test_declared_key_order() {
    const auto cs = compile_json_schema(J(R"({
        "type": "object",
        "additionalProperties": false,
        "required": ["reasoning", "answer"],
        "properties": {"reasoning": {"type": "string"}, "answer": {"type": "string"}, "note": {"type": "string"}}
    })"));
    EXPECT(accepts_complete(cs, {R"({"reasoning": "because", "answer": "42"})"}));
    EXPECT(accepts_complete(cs, {R"({"reasoning": "because", "answer": "42", "note": "x"})"}));
    EXPECT(!accepts_complete(cs, {R"({"answer": "42", "reasoning": "because"})"}));
    EXPECT(!accepts_complete(cs, {R"({"reasoning": "because"})"}));
    // The mask offers the declared first key, and after it only the next one (key prefixes that share their letters)
    JsonSchemaConstrainer c(cs);
    EXPECT(c.can_accept(R"({"re)") && !c.can_accept(R"({"an)"));
    const auto shared = compile_json_schema(J(R"({
        "type": "object",
        "required": ["abd", "abc", "a"],
        "properties": {"abd": {"type": "integer"}, "xyz": {"type": "integer"}, "abc": {"type": "integer"},
                       "a": {"type": "integer"}}
    })"));
    EXPECT(accepts_complete(shared, {R"({"abd": 1, "abc": 2, "a": 3})"}));
    EXPECT(accepts_complete(shared, {R"({"abd": 1, "xyz": 5, "abc": 2, "a": 3})"}));
    EXPECT(!accepts_complete(shared, {R"({"abc": 2, "abd": 1, "a": 3})"}));
    EXPECT(!accepts_complete(shared, {R"({"abd": 1, "abc": 2, "a": 3, "abd": 4})"}));
}

}  // namespace

int main() {
    return tona::test::run("test_json_schema_order", [] { test_declared_key_order(); });
}
