// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Incremental byte-level JSON Schema automaton (pushdown branch set with bounded nesting).
#include <algorithm>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

#include "server/schema/automaton_internal.h"
#include "server/schema/json_schema.h"

namespace tona::server::schema {

namespace detail {

namespace {

constexpr size_t kMaxBranches = 64;

void push_unique(std::vector<Branch>& out, const Branch& br) {
    if (out.size() >= kMaxBranches) return;
    if (std::find(out.begin(), out.end(), br) == out.end()) out.push_back(br);
}

void step_val_start_number(NodeKind kind, const Branch& br, uint8_t c, std::vector<Branch>& out);
void step_branch(const CompiledSchema& s, const Branch& br, uint8_t c, std::vector<Branch>& out);

void step_any_value(const CompiledSchema& s, const Branch& br, uint8_t c, std::vector<Branch>& out) {
    Branch next = br;
    Frame& f = next.frames[next.depth - 1];
    if (c == 'n' || c == 't' || c == 'f') {
        f.phase = kKeyword, f.pos = 1, f.sub = c == 'n' ? 0 : (c == 't' ? 1 : 2);
        return push_unique(out, next);
    }
    if (c == '"') {
        f.node = s.any_string_node, f.phase = kStrBody, f.sub = kUtf8Ready;
        return push_unique(out, next);
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        f.node = s.any_number_node;
        return step_val_start_number(NodeKind::Number, next, c, out);
    }
    if (next.nesting + 1 > kMaxDepth) return;
    if (c == '[')
        f.node = s.any_array_node, f.phase = kArrAfterOpen, f.sub = 0, next.nesting++, push_unique(out, next);
    else if (c == '{')
        f.node = s.any_object_node, f.phase = kObjAfterOpen, f.a = 0, f.sub = 0, next.nesting++, push_unique(out, next);
}

void step_val_start_enum(const CompiledSchema& s, const Branch& br, uint8_t c, std::vector<Branch>& out) {
    const uint16_t nid = br.frames[br.depth - 1].node;
    if (nid >= s.nodes.size()) return;
    const SchemaNode& node = s.nodes[nid];
    const auto hi_all = static_cast<uint16_t>(std::min<size_t>(node.literals.size(), kMaxEnumLiterals));
    const auto [lo, hi] = narrow_enum(node.literals, 0, hi_all, 0, c);
    if (lo >= hi) return;
    Branch next = br;
    if (lo + 1 == hi && node.literals[lo].size() == 1) {
        next.depth--;
    } else {
        Frame& f = next.frames[next.depth - 1];
        f.phase = kEnumMatch, f.a = lo, f.b = hi, f.pos = 1, f.sub = 0;
    }
    push_unique(out, next);
}

void step_val_start_number(NodeKind kind, const Branch& br, uint8_t c, std::vector<Branch>& out) {
    Branch next = br;
    Frame& f = next.frames[next.depth - 1];
    if (c == '-') {
        f.phase = kNumAfterSign, push_unique(out, next);
    } else if (c == '0') {
        if (kind == NodeKind::Integer)
            next.depth--;
        else
            f.phase = kNumZero;
        push_unique(out, next);
    } else if (c >= '1' && c <= '9') {
        f.phase = kNumIntDigits, push_unique(out, next);
    }
}

void step_val_start_container(const CompiledSchema& s, const Branch& br, uint8_t c, std::vector<Branch>& out) {
    const Frame& f0 = br.frames[br.depth - 1];
    const SchemaNode& node = s.nodes[f0.node];
    if (node.kind == NodeKind::Array && c == '[' && br.nesting + node.min_depth <= kMaxDepth) {
        Branch next = br;
        next.frames[next.depth - 1].phase = kArrAfterOpen, next.frames[next.depth - 1].sub = 0, next.nesting++;
        push_unique(out, next);
    } else if (node.kind == NodeKind::Object && c == '{' && br.nesting + node.min_depth <= kMaxDepth) {
        Branch next = br;
        next.frames[next.depth - 1].phase = kObjAfterOpen, next.frames[next.depth - 1].a = 0,
                                 next.frames[next.depth - 1].sub = 0, next.nesting++;
        push_unique(out, next);
    }
}

void step_val_start_scalar(NodeKind kind, const Branch& br, uint8_t c, std::vector<Branch>& out) {
    Branch next = br;
    Frame& f = next.frames[next.depth - 1];
    if (kind == NodeKind::Null && c == 'n')
        f.phase = kKeyword, f.pos = 1, f.sub = 0, push_unique(out, next);
    else if (kind == NodeKind::Bool && (c == 't' || c == 'f'))
        f.phase = kKeyword, f.pos = 1, f.sub = c == 't' ? 1 : 2, push_unique(out, next);
    else if (kind == NodeKind::String && c == '"')
        f.phase = kStrBody, f.sub = kUtf8Ready, push_unique(out, next);
}

void step_val_start(const CompiledSchema& s, const Branch& br, uint8_t c, std::vector<Branch>& out,
                    NodeBitset* visited = nullptr);

void step_val_start_anyof(const CompiledSchema& s, const Branch& br, const SchemaNode& node, uint8_t c,
                          std::vector<Branch>& out, NodeBitset* visited) {
    if (out.size() >= kMaxBranches) return;
    const uint16_t nid = br.frames[br.depth - 1].node;
    NodeBitset local_vis(visited ? 0 : s.nodes.size());
    NodeBitset* vis = visited ? visited : &local_vis;
    if (!vis->mark(nid)) return;
    for (const uint16_t alt : node.alts) {
        if (out.size() >= kMaxBranches) return;
        if (alt >= s.nodes.size()) continue;
        Branch sub = br;
        sub.frames[sub.depth - 1] = Frame{alt, 0, 0, 0, kValStart, 0};
        step_val_start(s, sub, c, out, vis);
    }
}

void step_val_start(const CompiledSchema& s, const Branch& br, uint8_t c, std::vector<Branch>& out,
                    NodeBitset* visited) {
    const Frame& f0 = br.frames[br.depth - 1];
    if (f0.node >= s.nodes.size()) return;
    if (is_ws(c)) {
        if (f0.sub < kMaxWs) {
            Branch next = br;
            next.frames[next.depth - 1].sub = static_cast<uint8_t>(f0.sub + 1);
            push_unique(out, next);
        }
        return;
    }
    const SchemaNode& node = s.nodes[f0.node];
    if (node.kind == NodeKind::Null || node.kind == NodeKind::Bool || node.kind == NodeKind::String)
        return step_val_start_scalar(node.kind, br, c, out);
    if (node.kind == NodeKind::Integer || node.kind == NodeKind::Number)
        return step_val_start_number(node.kind, br, c, out);
    if (node.kind == NodeKind::Enum) return step_val_start_enum(s, br, c, out);
    if (node.kind == NodeKind::Array || node.kind == NodeKind::Object) return step_val_start_container(s, br, c, out);
    if (node.kind == NodeKind::Any) return step_any_value(s, br, c, out);
    step_val_start_anyof(s, br, node, c, out, visited);
}

void step_number_int(bool is_int, Branch& next, uint8_t c, std::vector<Branch>& out) {
    Frame& f = next.frames[next.depth - 1];
    if (f.phase == kNumAfterSign) {
        if (c == '0') {
            if (is_int)
                next.depth--;
            else
                f.phase = kNumZero;
            push_unique(out, next);
        } else if (c >= '1' && c <= '9') {
            f.phase = kNumIntDigits, push_unique(out, next);
        }
        return;
    }
    if (f.phase == kNumIntDigits && c >= '0' && c <= '9') return push_unique(out, next);
    if (!is_int && c == '.')
        f.phase = kNumFracStart, push_unique(out, next);
    else if (!is_int && (c == 'e' || c == 'E'))
        f.phase = kNumExpStart, push_unique(out, next);
}

void step_number_exp(Branch& next, uint8_t c, std::vector<Branch>& out) {
    Frame& f = next.frames[next.depth - 1];
    if (f.phase == kNumExpStart && (c == '+' || c == '-')) {
        f.phase = kNumExpSign, push_unique(out, next);
    } else if (c >= '0' && c <= '9') {
        f.phase = kNumExpDigits, push_unique(out, next);
    }
}

void step_number_phase(const CompiledSchema& s, const Branch& br, uint8_t c, std::vector<Branch>& out) {
    Branch next = br;
    Frame& f = next.frames[next.depth - 1];
    if (f.phase <= kNumIntDigits) return step_number_int(s.nodes[f.node].kind == NodeKind::Integer, next, c, out);
    if (f.phase >= kNumExpStart) return step_number_exp(next, c, out);
    if (c >= '0' && c <= '9')
        f.phase = kNumFracDigits, push_unique(out, next);
    else if (f.phase == kNumFracDigits && (c == 'e' || c == 'E'))
        f.phase = kNumExpStart, push_unique(out, next);
}

void step_string_phase(const Branch& br, uint8_t c, std::vector<Branch>& out) {
    Branch next = br;
    Frame& f = next.frames[next.depth - 1];
    if (f.phase == kStrBody) {
        if (f.sub == kUtf8Ready && c == '"') {
            next.depth--, push_unique(out, next);
            return;
        }
        if (f.sub == kUtf8Ready && c == '\\') {
            f.phase = kStrEscape, f.sub = 0, push_unique(out, next);
            return;
        }
        uint8_t nsub = 0;
        if (utf8_step(f.sub, c, nsub)) f.sub = nsub, push_unique(out, next);
    } else if (f.phase == kStrEscape) {
        static constexpr std::string_view kEsc = "\"\\/bfnrt";
        if (kEsc.contains(static_cast<char>(c)))
            f.phase = kStrBody, f.sub = kUtf8Ready, push_unique(out, next);
        else if (c == 'u')
            f.phase = kStrHex, f.sub = 4, push_unique(out, next);
    } else if (f.phase == kStrHex && is_hex(c)) {
        if (f.sub == 1)
            f.phase = kStrBody, f.sub = kUtf8Ready;
        else
            f.sub--;
        push_unique(out, next);
    }
}

void step_array_phase(const CompiledSchema& s, const Branch& br, uint8_t c, std::vector<Branch>& out) {
    const Frame& f0 = br.frames[br.depth - 1];
    if (is_ws(c)) {
        if (f0.sub < kMaxWs) {
            Branch next = br;
            next.frames[next.depth - 1].sub = static_cast<uint8_t>(f0.sub + 1);
            push_unique(out, next);
        }
        return;
    }
    if (c == ']' && (f0.phase == kArrAfterOpen || f0.phase == kArrAfterItem)) {
        Branch next = br;
        next.depth--, next.nesting--, push_unique(out, next);
        return;
    }
    const uint16_t item_node = s.nodes[f0.node].item_node;
    if (br.depth >= kMaxStack || !prop_fits_depth(s, item_node, br.nesting)) return;
    if (f0.phase == kArrAfterItem) {
        if (c == ',') {
            Branch next = br;
            next.frames[next.depth - 1].phase = kArrAfterComma, next.frames[next.depth - 1].sub = 0;
            push_unique(out, next);
        }
        return;
    }
    Branch next = br;
    next.frames[next.depth - 1].phase = kArrAfterItem, next.frames[next.depth - 1].sub = 0;
    next.frames[next.depth++] = Frame{item_node, 0, 0, 0, kValStart, 0};
    step_branch(s, next, c, out);
}

void push_obj_add_key(const CompiledSchema& s, const SchemaNode& node, const Branch& br, std::vector<Branch>& out) {
    if (s.any_string_node >= s.nodes.size() || !prop_fits_depth(s, node.additional_node, br.nesting)) return;
    Branch next = br;
    const uint16_t obj_node = br.frames[br.depth - 1].node;
    const auto nprops = static_cast<uint16_t>(std::min<size_t>(node.props.size(), kMaxPropsPerObject));
    if (nprops == 0) {
        next.frames[next.depth - 1] = Frame{obj_node, kAddProp, 0, 0, kObjAfterKey, 0};
        next.frames[next.depth++] = Frame{s.any_string_node, 0, 0, 0, kStrBody, kUtf8Ready};
    } else {
        next.frames[next.depth - 1] = Frame{obj_node, 0, nprops, 1, kObjAddKey, kUtf8Ready};
    }
    push_unique(out, next);
}

void step_obj_open_or_comma(const CompiledSchema& s, const Branch& br, uint8_t c, std::vector<Branch>& out) {
    const Frame& f0 = br.frames[br.depth - 1];
    const SchemaNode& node = s.nodes[f0.node];
    if (is_ws(c)) {
        if (f0.sub < kMaxWs) {
            Branch next = br;
            next.frames[next.depth - 1].sub = static_cast<uint8_t>(f0.sub + 1);
            push_unique(out, next);
        }
        return;
    }
    if (f0.phase == kObjAfterOpen && c == '}' && obj_can_close(node, f0.a)) {
        Branch next = br;
        next.depth--, next.nesting--, push_unique(out, next);
        return;
    }
    if (c != '"' || br.depth >= kMaxStack) return;
    bool hit_req = false;
    uint16_t lo = f0.a;
    uint16_t hi = obj_key_stop(node, f0.a, hit_req);
    while (lo < hi && !prop_fits_depth(s, node.props[lo].value_node, br.nesting)) lo++;
    while (lo < hi && !prop_fits_depth(s, node.props[hi - 1].value_node, br.nesting)) hi--;
    if (lo < hi) {
        Branch next = br;
        next.frames[next.depth - 1] = Frame{f0.node, lo, hi, 1, kObjKey, 0};
        push_unique(out, next);
    }
    if (!hit_req) push_obj_add_key(s, node, br, out);
}

void diverge_obj_add_key(const CompiledSchema& s, const Branch& br, uint8_t utf8_sub, std::vector<Branch>& out) {
    if (br.depth >= kMaxStack || s.any_string_node >= s.nodes.size()) return;
    Branch next = br;
    const uint16_t obj_node = next.frames[next.depth - 1].node;
    next.frames[next.depth - 1] = Frame{obj_node, kAddProp, 0, 0, kObjAfterKey, 0};
    next.frames[next.depth++] = Frame{s.any_string_node, 0, 0, 0, kStrBody, utf8_sub};
    push_unique(out, next);
}

void step_obj_add_key_esc(const CompiledSchema& s, const SchemaNode& node, const Branch& br, uint8_t c,
                          std::vector<Branch>& out) {
    const Frame& f0 = br.frames[br.depth - 1];
    // Reject \uXXXX while still matching declared-key prefixes so escapes cannot alias a declared key.
    static constexpr std::string_view kCanonEsc = "\"\\bfnrt";
    if (c == '/') {
        const auto [lo, hi] = narrow_props_byte(node.props, f0.a, f0.b, f0.pos, '/');
        if (lo >= hi) return diverge_obj_add_key(s, br, kUtf8Ready, out);
        Branch next = br;
        next.frames[next.depth - 1] = Frame{f0.node, lo, hi, static_cast<uint16_t>(f0.pos + 1), kObjAddKey, kUtf8Ready};
        return push_unique(out, next);
    }
    if (!kCanonEsc.contains(static_cast<char>(c))) return;
    const auto [lo1, hi1] = narrow_props_byte(node.props, f0.a, f0.b, f0.pos, '\\');
    const auto [lo2, hi2] = lo1 < hi1 ? narrow_props_byte(node.props, lo1, hi1, static_cast<uint16_t>(f0.pos + 1), c)
                                      : std::pair<uint16_t, uint16_t>{0, 0};
    if (lo2 >= hi2) return diverge_obj_add_key(s, br, kUtf8Ready, out);
    Branch next = br;
    next.frames[next.depth - 1] = Frame{f0.node, lo2, hi2, static_cast<uint16_t>(f0.pos + 2), kObjAddKey, kUtf8Ready};
    push_unique(out, next);
}

void step_obj_add_key(const CompiledSchema& s, const SchemaNode& node, const Branch& br, uint8_t c,
                      std::vector<Branch>& out) {
    const Frame& f0 = br.frames[br.depth - 1];
    if (f0.phase == kObjAddKeyEsc) return step_obj_add_key_esc(s, node, br, c, out);
    if (f0.sub == kUtf8Ready && c == '"') {
        if (add_key_exact_match(node.props, f0.a, f0.b, f0.pos)) return;
        Branch next = br;
        next.frames[next.depth - 1] = Frame{f0.node, kAddProp, 0, 0, kObjAfterKey, 0};
        return push_unique(out, next);
    }
    if (f0.sub == kUtf8Ready && c == '\\') {
        Branch next = br;
        next.frames[next.depth - 1].phase = kObjAddKeyEsc;
        return push_unique(out, next);
    }
    uint8_t nsub = 0;
    if (!utf8_step(f0.sub, c, nsub)) return;
    const auto [lo, hi] = narrow_props_byte(node.props, f0.a, f0.b, f0.pos, c);
    if (lo >= hi) return diverge_obj_add_key(s, br, nsub, out);
    Branch next = br;
    next.frames[next.depth - 1] = Frame{f0.node, lo, hi, static_cast<uint16_t>(f0.pos + 1), kObjAddKey, nsub};
    push_unique(out, next);
}

void step_obj_key(const CompiledSchema& s, const SchemaNode& node, const Branch& br, uint8_t c,
                  std::vector<Branch>& out) {
    const Frame& f0 = br.frames[br.depth - 1];
    const auto [lo, hi] = narrow_obj_keys(s, node, f0, br.nesting, c);
    if (lo >= hi) return;
    Branch next = br;
    const uint16_t npos = static_cast<uint16_t>(f0.pos + 1);
    if (lo + 1 == hi && node.props[lo].key_lit.size() == npos)
        next.frames[next.depth - 1] = Frame{f0.node, lo, 0, 0, kObjAfterKey, 0};
    else
        next.frames[next.depth - 1] = Frame{f0.node, lo, hi, npos, kObjKey, 0};
    push_unique(out, next);
}

void step_obj_after_key_or_val(const CompiledSchema& s, const SchemaNode& node, const Branch& br, uint8_t c,
                               std::vector<Branch>& out) {
    const Frame& f0 = br.frames[br.depth - 1];
    if (f0.phase == kObjAfterKey) {
        if (c != ':' || br.depth >= kMaxStack) return;
        if (f0.a != kAddProp && f0.a >= node.props.size()) return;
        const uint16_t val = f0.a == kAddProp ? node.additional_node : node.props[f0.a].value_node;
        if (!prop_fits_depth(s, val, br.nesting)) return;
        Branch next = br;
        const uint16_t nxt = f0.a == kAddProp
                                 ? static_cast<uint16_t>(std::min<size_t>(node.props.size(), kMaxPropsPerObject))
                                 : static_cast<uint16_t>(f0.a + 1);
        next.frames[next.depth - 1] = Frame{f0.node, nxt, 0, 0, kObjAfterVal, 0};
        next.frames[next.depth++] = Frame{val, 0, 0, 0, kValStart, 0};
        push_unique(out, next);
    } else if (c == '}' && obj_can_close(node, f0.a)) {
        Branch next = br;
        next.depth--, next.nesting--, push_unique(out, next);
    } else if (c == ',' && br.depth < kMaxStack && obj_has_reachable_prop(s, node, f0.a, br.nesting)) {
        Branch next = br;
        next.frames[next.depth - 1].phase = kObjAfterComma, next.frames[next.depth - 1].sub = 0;
        push_unique(out, next);
    }
}

void step_object_phase(const CompiledSchema& s, const Branch& br, uint8_t c, std::vector<Branch>& out) {
    const Frame& f0 = br.frames[br.depth - 1];
    const SchemaNode& node = s.nodes[f0.node];
    if (f0.phase == kObjAfterOpen || f0.phase == kObjAfterComma) return step_obj_open_or_comma(s, br, c, out);
    if (f0.phase == kObjKey) return step_obj_key(s, node, br, c, out);
    if (f0.phase == kObjAddKey || f0.phase == kObjAddKeyEsc) return step_obj_add_key(s, node, br, c, out);
    if (is_ws(c)) {
        if (f0.sub < kMaxWs) {
            Branch next = br;
            next.frames[next.depth - 1].sub = static_cast<uint8_t>(f0.sub + 1);
            push_unique(out, next);
        }
        return;
    }
    step_obj_after_key_or_val(s, node, br, c, out);
}

void step_enum_match(const CompiledSchema& s, const Branch& br, uint8_t c, std::vector<Branch>& out) {
    const Frame& f = br.frames[br.depth - 1];
    const auto& lits = s.nodes[f.node].literals;
    if (f.a > f.b || f.b > lits.size()) return;
    const auto [lo, hi] = narrow_enum(lits, f.a, f.b, f.pos, c);
    if (lo >= hi) return;
    Branch next = br;
    const uint16_t npos = static_cast<uint16_t>(f.pos + 1);
    if (lo + 1 == hi && lits[lo].size() == npos)
        next.depth--;
    else
        next.frames[next.depth - 1] = Frame{f.node, lo, hi, npos, kEnumMatch, 0};
    push_unique(out, next);
}

void step_branch(const CompiledSchema& s, const Branch& br, uint8_t c, std::vector<Branch>& out) {
    if (br.depth == 0 || out.size() >= kMaxBranches) return;
    const Frame& f = br.frames[br.depth - 1];
    if (f.node >= s.nodes.size()) return;
    if (can_pop(s, f)) {
        Branch popped = br;
        popped.depth--;
        step_branch(s, popped, c, out);
    }
    if (f.phase == kValStart) return step_val_start(s, br, c, out);
    if (f.phase == kKeyword) {
        const std::string_view kw = keyword_text(f.sub);
        if (c != static_cast<uint8_t>(kw[f.pos])) return;
        Branch next = br;
        if (++next.frames[next.depth - 1].pos == kw.size()) next.depth--;
        return push_unique(out, next);
    }
    if (f.phase <= kNumExpDigits) return step_number_phase(s, br, c, out);
    if (f.phase <= kStrHex) return step_string_phase(br, c, out);
    if (f.phase == kEnumMatch) return step_enum_match(s, br, c, out);
    if (f.phase <= kArrAfterComma) return step_array_phase(s, br, c, out);
    step_object_phase(s, br, c, out);
}

}  // namespace

void step_branches(const CompiledSchema& s, const std::vector<Branch>& in, uint8_t c, std::vector<Branch>& out) {
    out.clear();
    for (const Branch& br : in) step_branch(s, br, c, out);
}

}  // namespace detail

JsonSchemaConstrainer::JsonSchemaConstrainer(std::shared_ptr<const CompiledSchema> schema)
    : schema_(std::move(schema)) {
    Branch init;
    init.depth = 1;
    init.frames[0] = Frame{schema_->root, 0, 0, 0, detail::kValStart, 0};
    branches_.push_back(init);
}

bool JsonSchemaConstrainer::can_accept(std::string_view text) const {
    if (text.empty()) return !branches_.empty();
    std::vector<Branch> cur = branches_, nxt;
    for (const char ch : text) {
        detail::step_branches(*schema_, cur, static_cast<uint8_t>(ch), nxt);
        if (nxt.empty()) return false;
        cur.swap(nxt);
    }
    return true;
}

bool JsonSchemaConstrainer::advance(std::string_view text) {
    std::vector<Branch> cur = branches_, nxt;
    for (const char ch : text) {
        detail::step_branches(*schema_, cur, static_cast<uint8_t>(ch), nxt);
        if (nxt.empty()) return false;
        cur.swap(nxt);
    }
    branches_ = std::move(cur);
    return true;
}

bool JsonSchemaConstrainer::is_complete() const {
    for (const Branch& br : branches_)
        if (detail::is_branch_complete(*schema_, br)) return true;
    return false;
}

}  // namespace tona::server::schema
