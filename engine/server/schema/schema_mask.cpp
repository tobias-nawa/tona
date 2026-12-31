// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Vocabulary indexing, first-byte reachability, and fast per-step token mask computation for JsonSchemaConstrainer.
#include <algorithm>
#include <bit>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "server/schema/automaton_internal.h"
#include "server/schema/json_schema.h"

namespace tona::server::schema {

namespace {

using detail::FirstBytes;
using detail::NodeBitset;

void collect_branch_first(const CompiledSchema& s, const Branch& br, FirstBytes& fb);

void collect_val_start_first(const CompiledSchema& s, const Branch& br, FirstBytes& fb, NodeBitset* visited = nullptr);

void collect_val_start_anyof(const CompiledSchema& s, const Branch& br, const SchemaNode& node, FirstBytes& fb,
                             NodeBitset* visited) {
    NodeBitset local_vis(visited ? 0 : s.nodes.size());
    NodeBitset* vis = visited ? visited : &local_vis;
    if (!vis->mark(br.frames[br.depth - 1].node)) return;
    for (const uint16_t alt : node.alts) {
        if (alt >= s.nodes.size()) continue;
        Branch sub = br;
        sub.frames[sub.depth - 1] = Frame{alt, 0, 0, 0, detail::kValStart, kMaxWs};
        collect_val_start_first(s, sub, fb, vis);
    }
}

void collect_val_start_complex(const CompiledSchema& s, const Branch& br, const SchemaNode& node, FirstBytes& fb,
                               NodeBitset* visited) {
    if (node.kind == NodeKind::Enum) {
        for (const std::string& lit : node.literals)
            if (!lit.empty()) fb.set(static_cast<uint8_t>(lit[0]));
    } else if (node.kind == NodeKind::Array) {
        if (br.nesting + node.min_depth <= kMaxDepth) fb.set('[');
    } else if (node.kind == NodeKind::Object) {
        if (br.nesting + node.min_depth <= kMaxDepth) fb.set('{');
    } else if (node.kind == NodeKind::AnyOf) {
        collect_val_start_anyof(s, br, node, fb, visited);
    } else {
        fb.set('n'), fb.set('t'), fb.set('f'), fb.set('"'), fb.set('-'), fb.set_range('0', '9');
        if (br.nesting + 1 <= kMaxDepth) fb.set('['), fb.set('{');
    }
}

void collect_val_start_first(const CompiledSchema& s, const Branch& br, FirstBytes& fb, NodeBitset* visited) {
    const Frame& f = br.frames[br.depth - 1];
    if (f.node >= s.nodes.size()) return;
    if (f.sub < kMaxWs) fb.set_ws();
    const SchemaNode& node = s.nodes[f.node];
    if (node.kind == NodeKind::Null) return fb.set('n');
    if (node.kind == NodeKind::Bool) return fb.set('t'), fb.set('f');
    if (node.kind == NodeKind::Integer || node.kind == NodeKind::Number) return fb.set('-'), fb.set_range('0', '9');
    if (node.kind == NodeKind::String) return fb.set('"');
    collect_val_start_complex(s, br, node, fb, visited);
}

void collect_utf8_cont_first(uint8_t sub, FirstBytes& fb) {
    if (sub == detail::kUtf8E0)
        fb.set_range(0xA0, 0xBF);
    else if (sub == detail::kUtf8ED)
        fb.set_range(0x80, 0x9F);
    else if (sub == detail::kUtf8F0)
        fb.set_range(0x90, 0xBF);
    else if (sub == detail::kUtf8F4)
        fb.set_range(0x80, 0x8F);
    else
        fb.set_range(0x80, 0xBF);
}

void collect_string_first(const Frame& f, FirstBytes& fb) {
    if (f.phase == detail::kStrBody) {
        if (f.sub == detail::kUtf8Ready) {
            fb.plain_str = true;
            fb.set_range(0x20, 0x7F), fb.set_range(0xC2, 0xF4);
        } else {
            collect_utf8_cont_first(f.sub, fb);
        }
    } else if (f.phase == detail::kStrEscape) {
        for (const char ch : std::string_view("\"\\/bfnrtu")) fb.set(static_cast<uint8_t>(ch));
    } else if (f.phase == detail::kStrHex) {
        fb.set_range('0', '9'), fb.set_range('a', 'f'), fb.set_range('A', 'F');
    }
}

void collect_add_key_first(const SchemaNode& node, const Frame& f, FirstBytes& fb) {
    if (f.phase == detail::kObjAddKeyEsc) {
        for (const char ch : std::string_view("\"\\/bfnrt")) fb.set(static_cast<uint8_t>(ch));
        return;
    }
    if (f.sub != detail::kUtf8Ready) return collect_utf8_cont_first(f.sub, fb);
    fb.plain_str = true;
    fb.set_range(0x20, static_cast<uint8_t>('"' - 1));
    fb.set_range(static_cast<uint8_t>('"' + 1), 0x7F);
    fb.set_range(0xC2, 0xF4);
    if (!detail::add_key_exact_match(node.props, f.a, f.b, f.pos)) fb.set('"');
}

void collect_number_first(const CompiledSchema& s, const Frame& f, FirstBytes& fb) {
    const bool is_int = s.nodes[f.node].kind == NodeKind::Integer;
    if (f.phase == detail::kNumAfterSign || f.phase == detail::kNumFracStart || f.phase == detail::kNumExpSign ||
        f.phase == detail::kNumExpDigits)
        return fb.set_range('0', '9');
    if (f.phase == detail::kNumZero) return fb.set('.'), fb.set('e'), fb.set('E');
    if (f.phase == detail::kNumIntDigits) {
        fb.set_range('0', '9');
        if (!is_int) fb.set('.'), fb.set('e'), fb.set('E');
        return;
    }
    if (f.phase == detail::kNumFracDigits) return fb.set_range('0', '9'), fb.set('e'), fb.set('E');
    if (f.phase == detail::kNumExpStart) return fb.set('+'), fb.set('-'), fb.set_range('0', '9');
}

void collect_array_first(const CompiledSchema& s, const Branch& br, const SchemaNode& node, FirstBytes& fb) {
    const Frame& f = br.frames[br.depth - 1];
    const bool can_item = br.depth < kMaxStack && detail::prop_fits_depth(s, node.item_node, br.nesting);
    if (f.phase == detail::kArrAfterItem) {
        fb.set(']');
        if (can_item) fb.set(',');
        return;
    }
    if (f.phase == detail::kArrAfterOpen) fb.set(']');
    if (can_item) {
        Branch sub = br;
        sub.frames[sub.depth++] = Frame{node.item_node, 0, 0, 0, detail::kValStart, kMaxWs};
        collect_val_start_first(s, sub, fb);
    }
}

void collect_object_first(const CompiledSchema& s, const Branch& br, const SchemaNode& node, FirstBytes& fb) {
    const Frame& f = br.frames[br.depth - 1];
    if (f.phase == detail::kObjAfterKey) {
        if (br.depth < kMaxStack) fb.set(':');
        return;
    }
    const bool has_more = br.depth < kMaxStack && detail::obj_has_reachable_prop(s, node, f.a, br.nesting);
    if (f.phase == detail::kObjAfterVal) {
        if (detail::obj_can_close(node, f.a)) fb.set('}');
        if (has_more) fb.set(',');
        return;
    }
    if (f.phase == detail::kObjAfterOpen && detail::obj_can_close(node, f.a)) fb.set('}');
    if (has_more) fb.set('"');
}

void collect_container_first(const CompiledSchema& s, const Branch& br, FirstBytes& fb) {
    const Frame& f = br.frames[br.depth - 1];
    if (f.node >= s.nodes.size()) return;
    const SchemaNode& node = s.nodes[f.node];
    if (f.phase == detail::kObjKey) {
        const size_t hi = std::min<size_t>(f.b, node.props.size());
        for (size_t i = f.a; i < hi; i++) {
            if (!detail::prop_fits_depth(s, node.props[i].value_node, br.nesting)) continue;
            const std::string& key = node.props[i].key_lit;
            // Declared order: keys between the first and the last of the candidates may not share the bytes read
            if (f.pos < key.size() && key.compare(0, f.pos, node.props[f.a].key_lit, 0, f.pos) == 0)
                fb.set(static_cast<uint8_t>(key[f.pos]));
        }
        return;
    }
    if (f.phase == detail::kObjAddKey || f.phase == detail::kObjAddKeyEsc) return collect_add_key_first(node, f, fb);
    if (f.sub < kMaxWs) fb.set_ws();
    if (f.phase <= detail::kArrAfterComma) return collect_array_first(s, br, node, fb);
    collect_object_first(s, br, node, fb);
}

void collect_branch_first(const CompiledSchema& s, const Branch& br, FirstBytes& fb) {
    if (br.depth == 0) return;
    const Frame& f = br.frames[br.depth - 1];
    if (f.node >= s.nodes.size()) return;
    if (detail::can_pop(s, f)) {
        Branch popped = br;
        popped.depth--;
        collect_branch_first(s, popped, fb);
    }
    if (f.phase == detail::kValStart) return collect_val_start_first(s, br, fb);
    if (f.phase == detail::kKeyword) return fb.set(static_cast<uint8_t>(detail::keyword_text(f.sub)[f.pos]));
    if (f.phase >= detail::kNumAfterSign && f.phase <= detail::kNumExpDigits) return collect_number_first(s, f, fb);
    if (f.phase >= detail::kStrBody && f.phase <= detail::kStrHex) return collect_string_first(f, fb);
    if (f.phase == detail::kEnumMatch) {
        const auto& lits = s.nodes[f.node].literals;
        const size_t hi = std::min<size_t>(f.b, lits.size());
        for (size_t i = f.a; i < hi; i++)
            if (lits[i].size() > f.pos) fb.set(static_cast<uint8_t>(lits[i][f.pos]));
        return;
    }
    collect_container_first(s, br, fb);
}

bool accepts_tail(const CompiledSchema& s, const std::vector<Branch>& after_first, std::string_view tail,
                  std::vector<Branch>& cur, std::vector<Branch>& nxt) {
    cur = after_first;
    for (const char ch : tail) {
        detail::step_branches(s, cur, static_cast<uint8_t>(ch), nxt);
        if (nxt.empty()) return false;
        cur.swap(nxt);
    }
    return true;
}

struct MaskScratch {
    std::vector<Branch> after_first;
    std::vector<Branch> cur;
    std::vector<Branch> nxt;
};

void fill_bucket_mask(const CompiledSchema& schema, const std::vector<Branch>& branches, const VocabIndex& vocab,
                      uint8_t b, MaskScratch& sc, std::vector<uint8_t>& out_mask) {
    const auto& bucket = vocab.bucket(b);
    if (bucket.empty()) return;
    detail::step_branches(schema, branches, b, sc.after_first);
    if (sc.after_first.empty()) return;
    const bool next_plain = detail::has_plain_str_body(sc.after_first);
    for (const int32_t id : bucket) {
        const auto uid = static_cast<size_t>(id);
        if (out_mask[uid] != 0) continue;
        const std::string_view piece = vocab.text(id);
        if (piece.size() == 1 || (next_plain && vocab.is_pure_string_tail(id)) ||
            accepts_tail(schema, sc.after_first, piece.substr(1), sc.cur, sc.nxt))
            out_mask[uid] = 1;
    }
}

}  // namespace

void VocabIndex::index_piece(int32_t id, std::string_view piece) {
    if (piece.empty()) return;
    const auto uid = static_cast<size_t>(id);
    const auto off = static_cast<uint32_t>(bytes_.size());
    bytes_.insert(bytes_.end(), piece.begin(), piece.end());
    spans_[uid] = {off, static_cast<uint32_t>(piece.size())};
    buckets_[static_cast<uint8_t>(piece[0])].push_back(id);
    if (detail::is_pure_string_piece(piece)) pure_string_mask_[uid] = 1;
    if (piece.size() > 1 && detail::is_pure_string_piece(piece.substr(1))) pure_tail_[uid] = 1;
}

VocabIndex::VocabIndex(const Tokenizer& tok, size_t vocab_size, const std::vector<int32_t>& stops,
                       const std::vector<int32_t>& excluded) {
    const int32_t nv = std::max(0, tok.n_vocab());
    const size_t V = std::max(vocab_size, static_cast<size_t>(nv));
    spans_.resize(V);
    pure_string_mask_.assign(V, 0);
    pure_tail_.assign(V, 0);
    std::vector<uint8_t> skip(V, 0);
    for (const int32_t id : stops)
        if (id >= 0 && static_cast<size_t>(id) < V) skip[static_cast<size_t>(id)] = 1, stops_.push_back(id);
    for (const int32_t id : excluded)
        if (id >= 0 && static_cast<size_t>(id) < V) skip[static_cast<size_t>(id)] = 1;
    for (int32_t id = 0; id < nv; id++) {
        if (skip[static_cast<size_t>(id)]) continue;
        const std::string piece = tok.decode(id, false);
        if (!piece.empty()) index_piece(id, piece);
    }
}

VocabIndex VocabIndex::from_pieces(const std::vector<std::string>& pieces, const std::vector<int32_t>& stops) {
    VocabIndex idx;
    const size_t V = pieces.size();
    idx.spans_.resize(V);
    idx.pure_string_mask_.assign(V, 0);
    idx.pure_tail_.assign(V, 0);
    std::vector<uint8_t> skip(V, 0);
    for (const int32_t id : stops)
        if (id >= 0 && static_cast<size_t>(id) < V) skip[static_cast<size_t>(id)] = 1, idx.stops_.push_back(id);
    for (size_t id = 0; id < V; id++)
        if (!skip[id] && !pieces[id].empty()) idx.index_piece(static_cast<int32_t>(id), pieces[id]);
    return idx;
}

bool JsonSchemaConstrainer::can_continue() const {
    FirstBytes fb;
    for (const Branch& br : branches_) collect_branch_first(*schema_, br, fb);
    for (const uint64_t w : fb.bits)
        if (w != 0) return true;
    return false;
}

void JsonSchemaConstrainer::compute_mask(const VocabIndex& vocab, std::vector<uint8_t>& out_mask) const {
    const size_t V = vocab.vocab_size();
    out_mask.resize(V);
    if (V == 0) return;

    FirstBytes fb;
    for (const Branch& br : branches_) collect_branch_first(*schema_, br, fb);

    if (fb.plain_str)
        std::memcpy(out_mask.data(), vocab.pure_string_mask().data(), V);
    else
        std::memset(out_mask.data(), 0, V);

    MaskScratch sc;
    for (int w = 0; w < 4; w++) {
        uint64_t word = fb.bits[w];
        while (word != 0) {
            const int bit = std::countr_zero(word);
            word &= word - 1;
            fill_bucket_mask(*schema_, branches_, vocab, static_cast<uint8_t>(w * 64 + bit), sc, out_mask);
        }
    }

    if (is_complete())
        for (const int32_t sid : vocab.stops()) out_mask[static_cast<size_t>(sid)] = 1;
}

}  // namespace tona::server::schema
