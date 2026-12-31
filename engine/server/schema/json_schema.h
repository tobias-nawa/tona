// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// JSON Schema compilation and incremental byte-level token masking for OpenAI response_format.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "base/json_safe.h"
#include "gguf/tokenizer.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::server::schema {

// Ordered: the keys of a schema stay in the order the request declares them, and so do the keys of the answer
using json = nlohmann::ordered_json;

inline constexpr int kMaxDepth = 16;
inline constexpr int kMaxCompileDepth = 32;
inline constexpr int kMaxJsonNestingDepth = tona::kMaxJsonNestingDepth;
inline constexpr int kMaxStack = 24;
inline constexpr uint8_t kMaxWs = 16;
inline constexpr uint16_t kNoNode = 0xFFFF;
inline constexpr uint16_t kAddProp = 0xFFFF;
// Strict bounds keeping all node, property, enum, and byte indices strictly below uint16_t sentinels.
inline constexpr size_t kMaxSchemaNodes = 8192;
inline constexpr size_t kMaxPropsPerObject = 4096;
inline constexpr size_t kMaxEnumLiterals = 4096;
inline constexpr size_t kMaxAnyOfAlts = 4096;
inline constexpr size_t kMaxLiteralBytes = 4096;
inline constexpr size_t kMaxSchemaStringBytes = size_t(1) << 20;

enum class NodeKind : uint8_t { Null, Bool, Integer, Number, String, Enum, Array, Object, AnyOf, Any };

struct PropSpec {
    std::string key_lit;  // canonical JSON-encoded key including quotes, e.g. "\"amount\""
    uint16_t value_node = kNoNode;
    bool required = false;
};

struct SchemaNode {
    std::vector<std::string> literals;   // Enum: sorted unique canonical JSON literals
    std::vector<PropSpec> props;         // Object: declared order, then required keys not declared (sorted)
    std::vector<uint16_t> alts;          // AnyOf: alternative node ids
    uint16_t item_node = kNoNode;        // Array: element schema node
    uint16_t additional_node = kNoNode;  // Object: schema for extra keys (kNoNode: forbidden)
    NodeKind kind = NodeKind::Any;
    uint8_t min_depth = 0;  // minimum container nesting required to complete this node
};

struct CompiledSchema {
    std::vector<SchemaNode> nodes;
    uint16_t root = 0;
    uint16_t any_node = kNoNode;
    uint16_t any_string_node = kNoNode;
    uint16_t any_number_node = kNoNode;
    uint16_t any_array_node = kNoNode;
    uint16_t any_object_node = kNoNode;
};

// Iterative O(N) check that raw JSON text does not nest objects/arrays deeper than max_depth (ignores braces inside
// string literals). Run before nlohmann::json::parse to prevent stack overflow on small thread stacks (e.g. Windows).
bool check_json_depth(std::string_view text, int max_depth = kMaxJsonNestingDepth);

// Compiles and validates a JSON Schema object. Throws std::invalid_argument on malformed or unsupported schemas.
std::shared_ptr<const CompiledSchema> compile_json_schema(const json& schema);

// Compiles a permissive RFC 8259 JSON object schema (response_format: {type: "json_object"}).
std::shared_ptr<const CompiledSchema> compile_json_object();

// Precomputed vocabulary table for fast per-step logit masking (built once per Generator).
// Splits unconditionally valid plain JSON string tokens from context-dependent tokens (XGrammar, arXiv:2411.15100)
// and groups tokens into 256 buckets by their leading byte.
class VocabIndex {
public:
    VocabIndex() = default;
    VocabIndex(const Tokenizer& tok, size_t vocab_size, const std::vector<int32_t>& stops,
               const std::vector<int32_t>& excluded = {});
    static VocabIndex from_pieces(const std::vector<std::string>& pieces, const std::vector<int32_t>& stops);

    size_t vocab_size() const { return spans_.size(); }
    bool empty() const { return spans_.empty(); }
    std::string_view text(int32_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= spans_.size()) return {};
        const Span& sp = spans_[static_cast<size_t>(id)];
        return {bytes_.data() + sp.off, sp.len};
    }
    const std::vector<int32_t>& stops() const { return stops_; }
    const std::vector<int32_t>& bucket(uint8_t first_byte) const { return buckets_[first_byte]; }
    const std::vector<uint8_t>& pure_string_mask() const { return pure_string_mask_; }
    bool is_pure_string_tail(int32_t id) const { return pure_tail_[static_cast<size_t>(id)] != 0; }

private:
    struct Span {
        uint32_t off = 0;
        uint32_t len = 0;
    };
    void index_piece(int32_t id, std::string_view piece);

    std::vector<char> bytes_;
    std::vector<Span> spans_;
    std::array<std::vector<int32_t>, 256> buckets_;
    std::vector<uint8_t> pure_string_mask_;
    std::vector<uint8_t> pure_tail_;
    std::vector<int32_t> stops_;
};

struct Frame {
    uint16_t node = 0;
    uint16_t a = 0;    // Object: prop_idx (or kAddProp) or kObjKey/kObjAddKey lo | Enum: lo
    uint16_t b = 0;    // Object kObjKey/kObjAddKey: hi | Enum: hi
    uint16_t pos = 0;  // byte offset inside literal/key/keyword
    uint8_t phase = 0;
    uint8_t sub = 0;  // ws count | UTF-8/escape sub-state | keyword choice
    bool operator==(const Frame&) const = default;
};

struct Branch {
    std::array<Frame, kMaxStack> frames{};
    uint8_t depth = 0;
    uint8_t nesting = 0;  // active Object/Array nesting depth (bounded by kMaxDepth)
    bool operator==(const Branch& o) const {
        if (depth != o.depth || nesting != o.nesting) return false;
        for (uint8_t i = 0; i < depth; i++)
            if (!(frames[i] == o.frames[i])) return false;
        return true;
    }
};

// Incremental byte-level automaton enforcing a CompiledSchema across arbitrary multi-byte BPE tokens.
class JsonSchemaConstrainer {
public:
    explicit JsonSchemaConstrainer(std::shared_ptr<const CompiledSchema> schema);

    bool can_accept(std::string_view text) const;
    bool advance(std::string_view text);
    bool is_complete() const;
    bool can_continue() const;

    // Writes a 0/1 mask of length vocab.vocab_size() for all allowed next tokens.
    void compute_mask(const VocabIndex& vocab, std::vector<uint8_t>& out_mask) const;

private:
    std::shared_ptr<const CompiledSchema> schema_;
    std::vector<Branch> branches_;
};

}  // namespace tona::server::schema
