// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// JSON Schema validation and compilation into CompiledSchema IR.
#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "server/schema/json_schema.h"

namespace tona::server::schema {

namespace {

constexpr uint8_t kInfDepth = 255;

bool is_annotation_key(std::string_view k) {
    static constexpr std::array<std::string_view, 10> kNotes = {"$schema",     "$id",      "$comment", "title",
                                                                "description", "default",  "examples", "deprecated",
                                                                "readOnly",    "writeOnly"};
    return std::find(kNotes.begin(), kNotes.end(), k) != kNotes.end();
}

bool is_supported_key(std::string_view k, bool is_root) {
    if (is_annotation_key(k)) return true;
    if (is_root && (k == "$defs" || k == "definitions")) return true;
    static constexpr std::array<std::string_view, 9> kConstraints = {
        "type", "properties", "required", "additionalProperties", "items", "enum", "const", "anyOf", "$ref"};
    return std::find(kConstraints.begin(), kConstraints.end(), k) != kConstraints.end();
}

void check_keywords(const json& s, bool is_root) {
    if (!s.is_object()) throw std::invalid_argument("json_schema: schema must be an object");
    for (auto it = s.begin(); it != s.end(); ++it)
        if (!is_supported_key(it.key(), is_root))
            throw std::invalid_argument("json_schema: unsupported keyword '" + it.key() + "'");
}

std::string unescape_pointer(std::string_view token) {
    std::string out;
    out.reserve(token.size());
    for (size_t i = 0; i < token.size(); i++) {
        if (token[i] == '~' && i + 1 < token.size()) {
            if (token[i + 1] == '1') {
                out += '/', i++;
                continue;
            }
            if (token[i + 1] == '0') {
                out += '~', i++;
                continue;
            }
        }
        out += token[i];
    }
    return out;
}

bool value_matches_type(const json& v, std::string_view t) {
    if (t == "null") return v.is_null();
    if (t == "boolean") return v.is_boolean();
    if (t == "integer") return v.is_number_integer();
    if (t == "number") return v.is_number();
    if (t == "string") return v.is_string();
    if (t == "array") return v.is_array();
    if (t == "object") return v.is_object();
    return false;
}

std::vector<std::string> parse_types(const json& t) {
    static constexpr std::array<std::string_view, 7> kValid = {"null",   "boolean", "integer", "number",
                                                               "string", "array",   "object"};
    auto valid = [&](const std::string& name) {
        if (std::find(kValid.begin(), kValid.end(), name) == kValid.end())
            throw std::invalid_argument("json_schema: unsupported type '" + name + "'");
    };
    if (t.is_string()) {
        const std::string s = t.get<std::string>();
        valid(s);
        return {s};
    }
    if (!t.is_array() || t.empty())
        throw std::invalid_argument("json_schema: type must be a string or non-empty array of strings");
    std::vector<std::string> out;
    std::set<std::string> seen;
    for (const auto& item : t) {
        if (!item.is_string()) throw std::invalid_argument("json_schema: type array entries must be strings");
        const std::string s = item.get<std::string>();
        valid(s);
        if (seen.insert(s).second) out.push_back(s);
    }
    return out;
}

class Compiler {
public:
    explicit Compiler(const json& root) : root_(root) {}

    std::shared_ptr<const CompiledSchema> run() {
        check_keywords(root_, true);
        init_any_helpers();
        load_defs("$defs");
        load_defs("definitions");
        out_->root = compile_node(root_, true);
        check_anyof_cycles();
        flatten_anyofs();
        compute_min_depths();
        return std::move(out_);
    }

    std::shared_ptr<const CompiledSchema> run_json_object() {
        init_any_helpers();
        out_->root = out_->any_object_node;
        compute_min_depths();
        return std::move(out_);
    }

private:
    uint16_t alloc_node(NodeKind kind) {
        if (out_->nodes.size() >= kMaxSchemaNodes) throw std::invalid_argument("json_schema: schema too large");
        const auto id = static_cast<uint16_t>(out_->nodes.size());
        SchemaNode n;
        n.kind = kind;
        out_->nodes.push_back(std::move(n));
        return id;
    }

    void add_string_bytes(size_t n) {
        if (n > kMaxLiteralBytes || n > kMaxSchemaStringBytes - total_string_bytes_)
            throw std::invalid_argument("json_schema: literal or property key exceeds size limit");
        total_string_bytes_ += n;
    }

    void init_any_helpers() {
        out_->any_node = alloc_node(NodeKind::Any);
        out_->any_string_node = alloc_node(NodeKind::String);
        out_->any_number_node = alloc_node(NodeKind::Number);
        out_->any_array_node = alloc_node(NodeKind::Array);
        out_->nodes[out_->any_array_node].item_node = out_->any_node;
        out_->any_object_node = alloc_node(NodeKind::Object);
        out_->nodes[out_->any_object_node].additional_node = out_->any_node;
    }

    void load_defs(const char* key) {
        if (!root_.contains(key)) return;
        const json& defs = root_[key];
        if (!defs.is_object()) throw std::invalid_argument(std::string("json_schema: ") + key + " must be an object");
        const std::string prefix = std::string("#/") + key + "/";
        for (auto it = defs.begin(); it != defs.end(); ++it) {
            if (!it.value().is_object())
                throw std::invalid_argument("json_schema: definition '" + it.key() + "' must be an object");
            defs_[prefix + it.key()] = {&it.value(), kNoNode};
        }
    }

    uint16_t resolve_ref(const json& s, bool is_root) {
        for (auto it = s.begin(); it != s.end(); ++it) {
            const bool root_def = is_root && (it.key() == "$defs" || it.key() == "definitions");
            if (it.key() != "$ref" && !is_annotation_key(it.key()) && !root_def)
                throw std::invalid_argument("json_schema: $ref cannot be combined with '" + it.key() + "'");
        }
        if (!s["$ref"].is_string()) throw std::invalid_argument("json_schema: $ref must be a string");
        const std::string ref = s["$ref"].get<std::string>();
        std::string key;
        if (ref.starts_with("#/$defs/"))
            key = "#/$defs/" + unescape_pointer(std::string_view(ref).substr(8));
        else if (ref.starts_with("#/definitions/"))
            key = "#/definitions/" + unescape_pointer(std::string_view(ref).substr(14));
        else
            throw std::invalid_argument("json_schema: unsupported $ref '" + ref + "'");
        const auto it = defs_.find(key);
        if (it == defs_.end()) throw std::invalid_argument("json_schema: unknown $ref '" + ref + "'");
        if (it->second.node != kNoNode) return it->second.node;
        // Pre-allocate an AnyOf wrapper slot so recursive $refs resolve cleanly to a fixed NodeId.
        const uint16_t slot = alloc_node(NodeKind::AnyOf);
        it->second.node = slot;
        const uint16_t target = compile_node(*it->second.src, false);
        out_->nodes[slot].alts = {target};
        return slot;
    }

    uint16_t compile_enum(const json& vals, const std::vector<std::string>& types) {
        if (!vals.is_array() || vals.empty())
            throw std::invalid_argument("json_schema: enum must be a non-empty array");
        if (vals.size() > kMaxEnumLiterals) throw std::invalid_argument("json_schema: too many enum values");
        std::vector<std::string> lits;
        lits.reserve(vals.size());
        for (const auto& v : vals) {
            if (!types.empty() && std::none_of(types.begin(), types.end(),
                                               [&](const std::string& t) { return value_matches_type(v, t); }))
                throw std::invalid_argument("json_schema: enum value does not match declared type");
            std::string lit = v.dump(-1, ' ', false, json::error_handler_t::replace);
            add_string_bytes(lit.size());
            lits.push_back(std::move(lit));
        }
        std::sort(lits.begin(), lits.end());
        lits.erase(std::unique(lits.begin(), lits.end()), lits.end());
        const uint16_t id = alloc_node(NodeKind::Enum);
        out_->nodes[id].literals = std::move(lits);
        return id;
    }

    uint16_t compile_array(const json& s) {
        uint16_t item = out_->any_node;
        if (s.contains("items")) {
            if (!s["items"].is_object()) throw std::invalid_argument("json_schema: items must be a schema object");
            item = compile_node(s["items"], false);
        }
        const uint16_t id = alloc_node(NodeKind::Array);
        out_->nodes[id].item_node = item;
        return id;
    }

    uint16_t compile_additional(const json& s) {
        if (!s.contains("additionalProperties")) return out_->any_node;
        const json& ap = s["additionalProperties"];
        if (ap.is_boolean()) return ap.get<bool>() ? out_->any_node : kNoNode;
        if (ap.is_object()) return compile_node(ap, false);
        throw std::invalid_argument("json_schema: additionalProperties must be a boolean or schema object");
    }

    void add_object_prop(std::vector<PropSpec>& props, const std::string& key, uint16_t val_node, bool required) {
        if (props.size() >= kMaxPropsPerObject) throw std::invalid_argument("json_schema: too many object properties");
        std::string key_lit = json(key).dump(-1, ' ', false, json::error_handler_t::replace);
        add_string_bytes(key_lit.size());
        props.push_back({std::move(key_lit), val_node, required});
    }

    uint16_t compile_object(const json& s) {
        const uint16_t add_node = compile_additional(s);
        std::set<std::string> req;
        if (s.contains("required")) {
            if (!s["required"].is_array()) throw std::invalid_argument("json_schema: required must be an array");
            if (s["required"].size() > kMaxPropsPerObject)
                throw std::invalid_argument("json_schema: too many required properties");
            for (const auto& r : s["required"]) {
                if (!r.is_string()) throw std::invalid_argument("json_schema: required entries must be strings");
                req.insert(r.get<std::string>());
            }
        }
        std::vector<PropSpec> props;
        std::set<std::string> declared;
        if (s.contains("properties")) {
            if (!s["properties"].is_object()) throw std::invalid_argument("json_schema: properties must be an object");
            if (s["properties"].size() > kMaxPropsPerObject)
                throw std::invalid_argument("json_schema: too many object properties");
            for (auto it = s["properties"].begin(); it != s["properties"].end(); ++it) {
                if (!it.value().is_object())
                    throw std::invalid_argument("json_schema: property '" + it.key() + "' must be a schema object");
                declared.insert(it.key());
                add_object_prop(props, it.key(), compile_node(it.value(), false), req.contains(it.key()));
            }
        }
        for (const std::string& k : req) {
            if (declared.contains(k)) continue;
            if (add_node == kNoNode)
                throw std::invalid_argument("json_schema: required property '" + k +
                                            "' missing from properties with additionalProperties: false");
            add_object_prop(props, k, add_node, true);
        }
        std::sort(props.begin(), props.end(),
                  [](const PropSpec& a, const PropSpec& b) { return a.key_lit < b.key_lit; });
        const uint16_t id = alloc_node(NodeKind::Object);
        out_->nodes[id].props = std::move(props);
        out_->nodes[id].additional_node = add_node;
        return id;
    }

    uint16_t compile_single_type(const json& s, std::string_view t) {
        if (t == "null") return alloc_node(NodeKind::Null);
        if (t == "boolean") return alloc_node(NodeKind::Bool);
        if (t == "integer") return alloc_node(NodeKind::Integer);
        if (t == "number") return alloc_node(NodeKind::Number);
        if (t == "string") return alloc_node(NodeKind::String);
        if (t == "array") return compile_array(s);
        return compile_object(s);
    }

    uint16_t compile_anyof(const json& s) {
        const json& alts = s["anyOf"];
        if (!alts.is_array() || alts.empty())
            throw std::invalid_argument("json_schema: anyOf must be a non-empty array");
        if (alts.size() > kMaxAnyOfAlts) throw std::invalid_argument("json_schema: too many anyOf alternatives");
        for (auto it = s.begin(); it != s.end(); ++it)
            if (it.key() != "anyOf" && !is_annotation_key(it.key()) && it.key() != "$defs" && it.key() != "definitions")
                throw std::invalid_argument("json_schema: anyOf cannot be combined with '" + it.key() + "'");
        std::vector<uint16_t> ids;
        ids.reserve(alts.size());
        for (const auto& a : alts) ids.push_back(compile_node(a, false));
        const uint16_t id = alloc_node(NodeKind::AnyOf);
        out_->nodes[id].alts = std::move(ids);
        return id;
    }

    static void check_keyword_type_fit(const json& s, const std::vector<std::string>& types) {
        if (types.empty()) return;
        const bool has_obj = std::find(types.begin(), types.end(), "object") != types.end();
        const bool has_arr = std::find(types.begin(), types.end(), "array") != types.end();
        if (!has_obj && (s.contains("properties") || s.contains("required") || s.contains("additionalProperties")))
            throw std::invalid_argument("json_schema: object keywords used with non-object type");
        if (!has_arr && s.contains("items"))
            throw std::invalid_argument("json_schema: items keyword used with non-array type");
    }

    uint16_t compile_node(const json& s, bool is_root) {
        const DepthGuard depth_guard(depth_);
        check_keywords(s, is_root);
        if (s.contains("$ref")) return resolve_ref(s, is_root);
        if (s.contains("anyOf")) return compile_anyof(s);
        std::vector<std::string> types;
        if (s.contains("type")) types = parse_types(s["type"]);
        check_keyword_type_fit(s, types);
        if (s.contains("const")) return compile_enum(json::array({s["const"]}), types);
        if (s.contains("enum")) return compile_enum(s["enum"], types);
        if (types.empty()) {
            if (s.contains("properties") || s.contains("required") || s.contains("additionalProperties"))
                return compile_object(s);
            if (s.contains("items")) return compile_array(s);
            return out_->any_node;
        }
        if (types.size() == 1) return compile_single_type(s, types[0]);
        std::vector<uint16_t> alts;
        alts.reserve(types.size());
        for (const std::string& t : types) alts.push_back(compile_single_type(s, t));
        const uint16_t id = alloc_node(NodeKind::AnyOf);
        out_->nodes[id].alts = std::move(alts);
        return id;
    }

    static void bump_anyof_depth(int& cur, int child_depth) {
        cur = std::max(cur, child_depth + 1);
        if (cur > kMaxCompileDepth) {
            throw std::invalid_argument("json_schema: schema nesting exceeds maximum compile depth (" +
                                        std::to_string(kMaxCompileDepth) + ")");
        }
    }

    void check_anyof_cycles() const {
        const size_t n = out_->nodes.size();
        std::vector<uint8_t> color(n, 0);
        std::vector<int> depth(n, 0);
        std::vector<std::pair<uint16_t, size_t>> stack;
        for (size_t i = 0; i < n; i++) {
            if (color[i] != 0) continue;
            color[i] = 1;
            stack.emplace_back(static_cast<uint16_t>(i), 0);
            while (!stack.empty()) {
                auto& [u, idx] = stack.back();
                const SchemaNode& node = out_->nodes[u];
                if (node.kind != NodeKind::AnyOf || idx >= node.alts.size()) {
                    const int finished_depth = depth[u];
                    color[u] = 2;
                    stack.pop_back();
                    if (!stack.empty()) bump_anyof_depth(depth[stack.back().first], finished_depth);
                    continue;
                }
                const uint16_t v = node.alts[idx++];
                if (color[v] == 1)
                    throw std::invalid_argument("json_schema: cyclic $ref without object or array boundary");
                if (color[v] == 0) {
                    color[v] = 1;
                    stack.emplace_back(v, 0);
                } else {
                    bump_anyof_depth(depth[u], depth[v]);
                }
            }
        }
    }

    std::vector<uint16_t> collect_anyof_leaves(uint16_t start, const std::vector<std::vector<uint16_t>>& flat,
                                               const std::vector<uint8_t>& done, std::vector<uint8_t>& seen) const {
        std::vector<uint16_t> stack = {start};
        std::vector<uint16_t> touched;
        std::vector<uint16_t> leaves;
        while (!stack.empty()) {
            const uint16_t u = stack.back();
            stack.pop_back();
            if (seen[u]) continue;
            seen[u] = 1;
            touched.push_back(u);
            const SchemaNode& node = out_->nodes[u];
            if (node.kind != NodeKind::AnyOf) {
                leaves.push_back(u);
                continue;
            }
            const auto& src = done[u] ? flat[u] : node.alts;
            for (const uint16_t a : src)
                if (!seen[a]) stack.push_back(a);
        }
        for (const uint16_t u : touched) seen[u] = 0;
        std::sort(leaves.begin(), leaves.end());
        if (leaves.size() > kMaxAnyOfAlts)
            throw std::invalid_argument("json_schema: too many flattened anyOf alternatives");
        return leaves;
    }

    void flatten_anyofs() {
        const size_t n = out_->nodes.size();
        std::vector<std::vector<uint16_t>> flat(n);
        std::vector<uint8_t> done(n, 0);
        std::vector<uint8_t> seen(n, 0);
        for (size_t i = 0; i < n; i++) {
            if (out_->nodes[i].kind != NodeKind::AnyOf) continue;
            flat[i] = collect_anyof_leaves(static_cast<uint16_t>(i), flat, done, seen);
            done[i] = 1;
        }
        for (size_t i = 0; i < n; i++)
            if (done[i]) out_->nodes[i].alts = std::move(flat[i]);
    }

    uint8_t next_min_depth(const SchemaNode& n, const std::vector<uint8_t>& d) const {
        if (n.kind == NodeKind::Array) return 1;
        if (n.kind == NodeKind::Object) {
            uint8_t req_max = 0;
            for (const PropSpec& p : n.props)
                if (p.required) req_max = std::max(req_max, d[p.value_node]);
            return req_max >= kInfDepth ? kInfDepth : static_cast<uint8_t>(std::min<int>(kInfDepth, req_max + 1));
        }
        if (n.kind == NodeKind::AnyOf) {
            uint8_t best = kInfDepth;
            for (const uint16_t a : n.alts) best = std::min(best, d[a]);
            return best;
        }
        return 0;
    }

    void compute_min_depths() {
        const size_t n = out_->nodes.size();
        std::vector<uint8_t> d(n, kInfDepth);
        for (size_t iter = 0; iter <= n; iter++) {
            bool changed = false;
            for (size_t i = 0; i < n; i++) {
                const uint8_t nd = next_min_depth(out_->nodes[i], d);
                if (nd < d[i]) d[i] = nd, changed = true;
            }
            if (!changed) break;
        }
        for (size_t i = 0; i < n; i++) out_->nodes[i].min_depth = d[i];
        if (d[out_->root] > kMaxDepth)
            throw std::invalid_argument("json_schema: schema exceeds maximum nesting depth (16) or has no base case");
    }

    struct DepthGuard {
        int& depth;
        explicit DepthGuard(int& d) : depth(d) {
            if (depth > kMaxCompileDepth) {
                throw std::invalid_argument("json_schema: schema nesting exceeds maximum compile depth (" +
                                            std::to_string(kMaxCompileDepth) + ")");
            }
            ++depth;
        }
        ~DepthGuard() { --depth; }
        DepthGuard(const DepthGuard&) = delete;
        DepthGuard& operator=(const DepthGuard&) = delete;
    };

    struct DefEntry {
        const json* src = nullptr;
        uint16_t node = kNoNode;
    };
    const json& root_;
    // Built as a plain object and handed to a shared_ptr at the end. With make_shared here, GCC 16 guesses at the
    // control block that json::dump() frees in add_object_prop, inlines the destructor of CompiledSchema into that
    // path, and reports an out-of-range access that cannot happen (-Warray-bounds, false alarm; every block that path
    // frees is the 32-byte control block of the dump's output adapter).
    std::unique_ptr<CompiledSchema> out_ = std::make_unique<CompiledSchema>();
    std::unordered_map<std::string, DefEntry> defs_;
    size_t total_string_bytes_ = 0;
    int depth_ = 0;
};

}  // namespace

bool check_json_depth(std::string_view text, int max_depth) { return tona::check_json_depth(text, max_depth); }

std::shared_ptr<const CompiledSchema> compile_json_schema(const json& schema) { return Compiler(schema).run(); }

std::shared_ptr<const CompiledSchema> compile_json_object() {
    static const json empty = json::object();
    return Compiler(empty).run_json_object();
}

}  // namespace tona::server::schema
