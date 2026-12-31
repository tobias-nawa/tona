// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for JSON Schema compilation, incremental byte-level automaton, UTF-8 / multi-byte BPE tokens,
// #278 document schemas, adversarial logit simulation, and 150K-vocab mask timing.
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "server/sampling.h"
#include "server/schema/json_schema_compile.h"
#include "testing/sanitizer.h"
#include "testing/test_support.h"

using tona::server::argmax_masked;
using tona::server::schema::compile_json_object;
using tona::server::schema::compile_json_schema;
using tona::server::schema::CompiledSchema;
using tona::server::schema::json;
using tona::server::schema::JsonSchemaConstrainer;
using tona::server::schema::VocabIndex;
using tona::test::throws;

namespace {

json J(const char* text) { return json::parse(text); }

bool accepts_complete(const std::shared_ptr<const CompiledSchema>& cs, const std::vector<std::string>& chunks) {
    JsonSchemaConstrainer c(cs);
    for (const std::string& s : chunks) {
        if (!c.can_accept(s) || !c.advance(s)) return false;
    }
    return c.is_complete();
}

json invoice_schema() {
    return J(R"({
        "type": "object",
        "additionalProperties": false,
        "required": ["sender", "date", "amount", "currency", "invoice_number", "due_date", "customer_number"],
        "properties": {
            "sender": {"type": "string"},
            "date": {"type": ["string", "null"]},
            "amount": {"type": "number"},
            "currency": {"enum": ["EUR", "USD", "CHF"]},
            "invoice_number": {"type": ["string", "null"]},
            "due_date": {"type": ["string", "null"]},
            "customer_number": {"type": ["string", "null"]}
        }
    })");
}

json tax_schema() {
    return J(R"({
        "type": "object",
        "additionalProperties": false,
        "required": ["office", "tax_year", "direction", "amount", "objection_deadline"],
        "properties": {
            "office": {"type": "string"},
            "tax_year": {"type": "integer"},
            "direction": {"type": "string", "enum": ["refund", "payment"]},
            "amount": {"type": "number"},
            "objection_deadline": {"anyOf": [{"type": "string"}, {"type": "null"}]}
        }
    })");
}

json contract_schema() {
    return J(R"({
        "$defs": {
            "Money": {
                "type": "object",
                "additionalProperties": false,
                "required": ["value", "currency"],
                "properties": {
                    "value": {"type": "number"},
                    "currency": {"enum": ["EUR", "USD", "CHF"]}
                }
            }
        },
        "type": "object",
        "additionalProperties": false,
        "required": ["party", "start", "term", "notice_period", "monthly_amount", "clauses"],
        "properties": {
            "party": {"type": "string"},
            "start": {"type": "string"},
            "term": {"type": ["string", "null"]},
            "notice_period": {"type": ["string", "null"]},
            "monthly_amount": {"anyOf": [{"$ref": "#/$defs/Money"}, {"type": "null"}]},
            "clauses": {"type": "array", "items": {"type": "string"}}
        }
    })");
}

void test_schema_validation_errors() {
    EXPECT(throws([] { compile_json_schema(J(R"("not an object")")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": "unknown"})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": []})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": [123]})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": "string", "pattern": "^[a-z]+$"})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": "number", "minimum": 0})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": "string", "format": "date"})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"allOf": [{"type": "string"}]})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"oneOf": [{"type": "string"}]})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"enum": []})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": "integer", "enum": ["bad"]})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": "array", "items": [{"type": "string"}]})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": "string", "properties": {"a": {"type": "string"}}})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": "object", "items": {"type": "string"}})")); }));
    EXPECT(throws(
        [] { compile_json_schema(J(R"({"type": "object", "additionalProperties": false, "required": ["x"]})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"$ref": "https://example.com/a.json"})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"$ref": "#/$defs/Missing"})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"$defs": {"A": {"$ref": "#/$defs/A"}}, "$ref": "#/$defs/A"})")); }));
    // Ungrounded recursive cycle (required child with no base case)
    EXPECT(throws([] {
        compile_json_schema(J(R"({
            "$defs": {"N": {"type": "object", "required": ["c"], "properties": {"c": {"$ref": "#/$defs/N"}}}},
            "$ref": "#/$defs/N"
        })"));
    }));
    // Non-recursive nesting deeper than kMaxDepth (16)
    json deep = J(R"({"type": "integer"})");
    for (int i = 0; i < 17; i++) deep = {{"type", "object"}, {"required", {"a"}}, {"properties", {{"a", deep}}}};
    EXPECT(throws([&] { compile_json_schema(deep); }));
}

void test_document_schemas_and_key_order() {
    const auto inv = compile_json_schema(invoice_schema());
    // Declared key order: sender, date, amount, currency, invoice_number, due_date, customer_number
    EXPECT(accepts_complete(inv, {R"({"sender": "Stadtwerke München GmbH", "date": "2026-11-01", "amount": 129.95, )",
                                  R"("currency": "EUR", "invoice_number": "RE-2026-0042", )",
                                  R"("due_date": "2026-11-15", "customer_number": null})"}));
    EXPECT(!accepts_complete(inv, {R"({"amount": 129.95, "currency": "EUR", "sender": "Acme"})"}));  // alphabetical
    // Extra key and disallowed enum value rejected
    const char* all = R"({"sender": "A", "date": null, "amount": 1, "currency": "EUR", "invoice_number": null, )";
    EXPECT(!accepts_complete(inv, {all, R"("due_date": null, "customer_number": null, "extra": 1})"}));
    EXPECT(!accepts_complete(inv, {R"({"sender": "A", "date": null, "amount": 1, "currency": "GBP"})"}));

    const auto tax = compile_json_schema(tax_schema());
    EXPECT(accepts_complete(tax, {R"({"office": "Finanzamt Köln-Mitte", "tax_year": 2025, "direction": "refund", )",
                                  R"("amount": -450.5, "objection_deadline": "2026-12-31"})"}));
    // Integer field rejects decimals and leading zeros
    for (const char* year : {"2025.5", "01"})
        EXPECT(!accepts_complete(tax, {R"({"office": "FA", "tax_year": )", year,
                                       R"(, "direction": "payment", "amount": 10, "objection_deadline": null})"}));

    const auto con = compile_json_schema(contract_schema());
    EXPECT(accepts_complete(
        con,
        {R"({"party": "Telekom Deutschland GmbH", "start": "2026-01-01", "term": null, "notice_period": "3 Monate", )",
         R"("monthly_amount": {"value": 49.99, "currency": "EUR"}, "clauses": ["§1 Leistung", "§2 Kündigung"]})"}));
    EXPECT(accepts_complete(con, {R"({"party": "Vermieter", "start": "2026-01-01", "term": "unbefristet", )",
                                  R"("notice_period": null, "monthly_amount": null, "clauses": []})"}));
}

void test_multibyte_bpe_escapes_and_utf8() {
    const auto cs = compile_json_schema(J(R"({
        "type": "object",
        "additionalProperties": false,
        "required": ["flag", "note", "num", "opt"],
        "properties": {
            "flag": {"type": "boolean"},
            "note": {"type": "string"},
            "num": {"type": "number"},
            "opt": {"type": ["string", "null"]}
        }
    })"));
    // Multi-character BPE tokens spanning quotes, colons, booleans, numbers, escapes, and split UTF-8 German umlauts
    const std::string ae1(1, static_cast<char>(0xC3)), ae2(1, static_cast<char>(0xA4));  // ä
    const std::string eu1(1, static_cast<char>(0xE2)), eu2(1, static_cast<char>(0x82)),
        eu3(1, static_cast<char>(0xAC));  // €
    const std::vector<std::string> pieces = {R"({"flag":)",
                                             "true,\"",
                                             "note\":\"",
                                             "Gr",
                                             ae1,
                                             ae2,
                                             "ße ",
                                             "öüß ",
                                             eu1,
                                             eu2 + eu3,
                                             R"( \"ok\" \\ \n \u00fc",)",
                                             R"("num":)",
                                             "-0.25e+2,",
                                             R"("opt":)",
                                             "null}"};
    EXPECT(accepts_complete(cs, pieces));

    // Closing quote in the middle of an incomplete UTF-8 sequence must be rejected
    JsonSchemaConstrainer mid(cs);
    EXPECT(mid.advance(R"({"flag":false,"note":")" + ae1));
    EXPECT(!mid.can_accept("\""));
    EXPECT(!mid.can_accept("a"));
    EXPECT(mid.can_accept(ae2 + "\""));

    // Invalid UTF-8 lead bytes, overlong C0/C1, surrogate ED A0 80, unescaped control chars, and bad escapes rejected
    JsonSchemaConstrainer bad(cs);
    EXPECT(bad.advance(R"({"flag":false,"note":")"));
    EXPECT(!bad.can_accept(std::string(1, static_cast<char>(0x80))));
    EXPECT(!bad.can_accept(std::string(1, static_cast<char>(0xC0))));
    EXPECT(!bad.can_accept(std::string("\xED\xA0\x80", 3)));
    EXPECT(!bad.can_accept("\n"));
    EXPECT(!bad.can_accept(R"(\x)"));
    EXPECT(!bad.can_accept(R"(\u123g)"));
    EXPECT(bad.can_accept(R"(\u00FC)"));
}

void test_recursive_ref_and_json_object() {
    const auto tree = compile_json_schema(J(R"({
        "$defs": {
            "Node": {
                "type": "object",
                "additionalProperties": false,
                "required": ["name", "children"],
                "properties": {
                    "name": {"type": "string"},
                    "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}
                }
            }
        },
        "$ref": "#/$defs/Node"
    })"));
    EXPECT(accepts_complete(tree, {R"({"name":"root","children":[{"name":"leaf","children":[]}]})"}));

    const auto obj = compile_json_object();
    EXPECT(accepts_complete(obj, {R"({"k":[1, true, false, null, "äöüß€", {"nested": 3.14}]})"}));
    EXPECT(!accepts_complete(obj, {R"([1, 2, 3])"}));
    EXPECT(!accepts_complete(obj, {R"("just a string")"}));
}

void test_edge_cases_and_utf8_ranges() {
    // Pointer unescaping (~0/~1), draft-07 definitions, const, optional props, additionalProperties as schema,
    // prefix-overlapping enum, discriminated anyOf, and implicit object/array/any schemas.
    const auto cs = compile_json_schema(J(R"({
        "definitions": {
            "a/b~c": {"const": "fixed"}
        },
        "type": "object",
        "additionalProperties": {"type": "integer"},
        "required": ["code", "tag", "req_extra"],
        "properties": {
            "code": {"enum": [1, 10, "x"]},
            "opt_a": {"type": "string", "description": "optional"},
            "tag": {"$ref": "#/definitions/a~1b~0c", "title": "ref note"},
            "u": {"anyOf": [
                {"type": "object", "additionalProperties": false, "required": ["k"], "properties": {"k": {"const": "a"}}},
                {"type": "object", "additionalProperties": false, "required": ["k", "v"], "properties": {"k": {"const": "b"}, "v": {"type": "integer"}}}
            ]}
        }
    })"));
    EXPECT(accepts_complete(cs, {R"(  {"code": 1, "tag": "fixed", "req_extra": -0, "extra": 7})"}));
    EXPECT(accepts_complete(
        cs, {R"({"code": 10, "opt_a": "hi", "tag": "fixed", "u": {"k": "b", "v": 0}, "req_extra": 42})"}));
    // Whitespace cap (kMaxWs = 16) prevents infinite whitespace loops
    JsonSchemaConstrainer ws(cs);
    EXPECT(ws.advance(std::string(16, ' ')));
    EXPECT(!ws.can_accept(" "));
    EXPECT(ws.can_accept("{"));
    // Prefix-overlapping enum: after "1", both complete and can continue with "0"
    const auto en = compile_json_schema(J(R"({"enum": [1, 10]})"));
    JsonSchemaConstrainer ec(en);
    EXPECT(ec.advance("1") && ec.is_complete() && ec.can_continue());
    EXPECT(ec.advance("0") && ec.is_complete() && !ec.can_continue());
    // Implicit object/array/any + number forms (0, -0, 0e0, 1.5e-2, 1E+2)
    EXPECT(accepts_complete(compile_json_schema(J(R"({})")), {R"({"a":[0,-0,0e0,1.5e-2,1E+2,true,false,null]})"}));
    EXPECT(accepts_complete(compile_json_schema(J(R"({"items": {"type": "integer"}})")), {"[-0, 0, -42, 7]"}));
    EXPECT(accepts_complete(compile_json_schema(J(R"({"properties": {"x": {"type": "null"}}})")), {R"({"x": null})"}));
    // All valid UTF-8 3-byte and 4-byte lead ranges (E0, ED, F0, F1..F3, F4) and escapes
    const auto str_s = compile_json_schema(J(R"({"type": "string"})"));
    EXPECT(accepts_complete(str_s, {"\"", "\xE0\xA0\x80", "\xED\x9F\xBF", "\xF0\x90\x80\x80", "\xF1\x80\x80\x80",
                                    "\xF4\x8F\xBF\xBF", R"(\"\\\/\b\f\n\r\t\u0041)", "\""}));
    JsonSchemaConstrainer u(str_s);
    EXPECT(u.advance("\""));
    EXPECT(!u.can_accept(std::string("\xE0\x9F\x80", 3)));
    EXPECT(!u.can_accept(std::string("\xF0\x8F\x80\x80", 4)));
    EXPECT(!u.can_accept(std::string("\xF4\x90\x80\x80", 4)));
    // Additional validation error branches
    EXPECT(throws([] { compile_json_schema(J(R"({"$defs": 5})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"$defs": {"A": 5}})")); }));
    EXPECT(throws(
        [] { compile_json_schema(J(R"({"$defs": {"A": {"type": "null"}}, "$ref": "#/$defs/A", "type": "null"})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"$ref": 123})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"anyOf": []})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"anyOf": [{"type": "null"}], "type": "null"})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": "object", "required": "a"})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": "object", "required": [1]})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": "object", "properties": []})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": "object", "properties": {"a": 1}})")); }));
    EXPECT(throws([] { compile_json_schema(J(R"({"type": "object", "additionalProperties": 1})")); }));
    // Depth limit on Any (16 nested arrays allowed, 17th rejected)
    EXPECT(accepts_complete(compile_json_schema(J(R"({})")), {std::string(16, '[') + std::string(16, ']')}));
    EXPECT(!accepts_complete(compile_json_schema(J(R"({})")), {std::string(17, '[') + std::string(17, ']')}));
}

// Build a synthetic BPE-like vocabulary mixing valid JSON pieces, multi-char combos, umlauts, and adversarial noise.
VocabIndex make_adversarial_vocab(int32_t& eos_id) {
    std::vector<std::string> pieces;
    // Single-byte ASCII printable chars (covers every possible JSON token)
    for (int c = 0x20; c < 0x7F; c++) pieces.emplace_back(1, static_cast<char>(c));
    pieces.emplace_back("\n");
    pieces.emplace_back("\t");
    // Multi-char JSON / BPE chunks
    for (const char* s : {R"({")",
                          R"(":")",
                          R"(": )",
                          R"(", ")",
                          R"(",)",
                          R"("})",
                          "true",
                          "false",
                          "null",
                          "EUR",
                          "USD",
                          "CHF",
                          "refund",
                          "payment",
                          "sender",
                          "amount",
                          "currency",
                          "date",
                          "due_date",
                          "invoice_number",
                          "customer_number",
                          "office",
                          "tax_year",
                          "direction",
                          "objection_deadline",
                          "12.50",
                          "2026",
                          "0,",
                          "München",
                          "äöüß€",
                          R"(\n)",
                          R"(\")",
                          R"(\u00fc)"})
        pieces.emplace_back(s);
    // Split UTF-8 bytes
    pieces.emplace_back(1, static_cast<char>(0xC3));
    pieces.emplace_back(1, static_cast<char>(0xA4));
    pieces.emplace_back(1, static_cast<char>(0xE2));
    pieces.emplace_back("\x82\xAC", 2);
    // Adversarial non-JSON noise tokens (last 8 are invalid everywhere, even inside JSON strings)
    for (const char* s : {"undefined", "NaN", "Infinity", "True", "False", "None", "extra_key", "<tool_call>"})
        pieces.emplace_back(s);
    for (const char* s :
         {"```json\n", "Sure! Here is the JSON:\n", "bad\nline", "bad\ttab", R"(\x00)", "\x80", "\xC0\xAF", "\x01"})
        pieces.emplace_back(s);
    eos_id = static_cast<int32_t>(pieces.size());
    pieces.emplace_back("<|im_end|>");
    return VocabIndex::from_pieces(pieces, {eos_id});
}

// Verifies a parsed JSON number has no decimal or exponent (nlohmann::json promotes >64-bit integers to float).
bool raw_field_is_integer(std::string_view raw, std::string_view key) {
    const size_t k = raw.find(key);
    const size_t c = k == std::string_view::npos ? std::string_view::npos : raw.find(':', k + key.size());
    const size_t s = c == std::string_view::npos ? std::string_view::npos : raw.find_first_not_of(" \t\n\r", c + 1);
    if (s == std::string_view::npos) return false;
    const size_t e = raw.find_first_of(",}] \t\n\r", s);
    return raw.substr(s, e - s).find_first_of(".eE") == std::string_view::npos;
}

void verify_adversarial_json(std::string_view name, std::string_view raw, const json& parsed) {
    EXPECT(parsed.is_object());
    if (name == "invoice") {
        EXPECT(parsed.size() == 7 && parsed.at("sender").is_string() && parsed.at("amount").is_number());
        const std::string cur = parsed.at("currency").get<std::string>();
        EXPECT(cur == "EUR" || cur == "USD" || cur == "CHF");
    } else if (name == "tax") {
        EXPECT(parsed.size() == 5 && parsed.at("tax_year").is_number() && raw_field_is_integer(raw, "\"tax_year\""));
        const std::string dir = parsed.at("direction").get<std::string>();
        EXPECT(dir == "refund" || dir == "payment");
    } else if (name == "contract") {
        EXPECT(parsed.size() == 6 && parsed.at("clauses").is_array());
    }
}

bool is_closing_hint(std::string_view p) {
    static constexpr std::array<std::string_view, 9> kHints = {"\"",  "}",      "]",    ",",    "null",
                                                               "EUR", "refund", "2026", "12.50"};
    return std::find(kHints.begin(), kHints.end(), p) != kHints.end();
}

void run_adversarial_trial(const VocabIndex& vocab, int32_t eos_id, std::string_view name,
                           const std::shared_ptr<const CompiledSchema>& cs, std::mt19937_64& rng) {
    const size_t V = vocab.vocab_size();
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> logits(V);
    std::vector<uint8_t> mask;
    JsonSchemaConstrainer c(cs);
    std::string generated;
    bool hit_eos = false;
    for (int step = 0; step < 300; step++) {
        for (size_t i = 0; i < V; i++) logits[i] = dist(rng);
        for (size_t i = V - 9; i < V; i++) logits[i] = 100.0f;
        for (size_t i = 0; i < V; i++)
            if (is_closing_hint(vocab.text(static_cast<int32_t>(i)))) logits[i] += 3.0f;
        c.compute_mask(vocab, mask);
        EXPECT(mask[static_cast<size_t>(eos_id)] == (c.is_complete() ? 1 : 0));
        const int32_t tok = argmax_masked(logits.data(), mask.data(), V);
        EXPECT(mask[static_cast<size_t>(tok)] == 1);
        if (tok == eos_id) {
            hit_eos = true;
            break;
        }
        const std::string_view piece = vocab.text(tok);
        EXPECT(c.advance(piece));
        generated.append(piece);
    }
    EXPECT(hit_eos && c.is_complete());
    try {  // valid numbers like 1.5e2026 overflow double in json::parse
        verify_adversarial_json(name, generated, json::parse(generated));
    } catch (const json::out_of_range& e) {
        std::fprintf(stderr, "json_schema: %.*s skipped out-of-range JSON number (%s)\n", static_cast<int>(name.size()),
                     name.data(), e.what());
    }
}

void test_adversarial_logit_simulation() {
    int32_t eos_id = -1;
    const VocabIndex vocab = make_adversarial_vocab(eos_id);
    const std::vector<std::pair<const char*, std::shared_ptr<const CompiledSchema>>> cases = {
        {"invoice", compile_json_schema(invoice_schema())},
        {"tax", compile_json_schema(tax_schema())},
        {"contract", compile_json_schema(contract_schema())},
        {"json_object", compile_json_object()},
    };
    std::mt19937_64 rng(2782026);
    for (const auto& [name, cs] : cases)
        for (int trial = 0; trial < 5; trial++) run_adversarial_trial(vocab, eos_id, name, cs, rng);
}

void test_150k_vocab_mask_latency() {
    constexpr size_t kVocab = 150000;
    std::vector<std::string> pieces;
    pieces.reserve(kVocab);
    for (int c = 0x20; c < 0x7F; c++) pieces.emplace_back(1, static_cast<char>(c));
    pieces.emplace_back("\n");
    for (size_t i = pieces.size(); i + 1 < kVocab; i++) {
        if (i % 20 == 0)
            pieces.push_back("\"tok" + std::to_string(i));
        else if (i % 20 == 1)
            pieces.push_back(std::to_string(i % 1000) + ",");
        else
            pieces.push_back("word" + std::to_string(i));
    }
    const int32_t eos_id = static_cast<int32_t>(pieces.size());
    pieces.emplace_back("<|im_end|>");
    const VocabIndex vocab = VocabIndex::from_pieces(pieces, {eos_id});

    const auto cs = compile_json_schema(invoice_schema());
    JsonSchemaConstrainer c(cs);
    std::vector<uint8_t> mask;
    const std::string_view trace_joined[] = {"{",
                                             R"("sender":")",
                                             "Stadtwerke ",
                                             "München",
                                             R"(",)",
                                             R"("date":"2026-11-01",)",
                                             R"("amount":)",
                                             "12.50,",
                                             R"("currency":"EUR",)",
                                             R"("invoice_number":"INV-1",)",
                                             R"("due_date":null,)",
                                             R"("customer_number":null)",
                                             R"(})"};

    const auto t0 = std::chrono::steady_clock::now();
    for (const std::string_view step : trace_joined) {
        c.compute_mask(vocab, mask);
        EXPECT(c.advance(step));
    }
    c.compute_mask(vocab, mask);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double per_step = ms / static_cast<double>(std::size(trace_joined) + 1);
    std::printf("150k vocab mask latency: %.3f ms/step (total %.2f ms over %zu steps)\n", per_step, ms,
                std::size(trace_joined) + 1);
    EXPECT(c.is_complete() && mask[static_cast<size_t>(eos_id)] == 1);
    if constexpr (tona::test::kOptimizedBuild) {
        EXPECT(per_step < 5.0 * tona::test::kTimeFactor);
    } else {
        EXPECT(per_step < 50.0 * tona::test::kTimeFactor);
    }
}

}  // namespace

int main() {
    return tona::test::run("test_json_schema", [] {
        test_schema_validation_errors();
        test_document_schemas_and_key_order();
        test_multibyte_bpe_escapes_and_utf8();
        test_recursive_ref_and_json_object();
        test_edge_cases_and_utf8_ranges();
        test_adversarial_logit_simulation();
        test_150k_vocab_mask_latency();
    });
}
