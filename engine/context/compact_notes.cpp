// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/compact_notes.h"

#include <algorithm>
#include <set>
#include <unordered_map>

#include "context/ledger/ledger_guard.h"
#include "context/rank.h"

namespace tona::context {

namespace {

constexpr const char* kAck = "Noted.";
constexpr const char* kHeader =
    "[Lookback ledger notes: active items from earlier in this session that fit this request and are not shown "
    "above]\n";
constexpr size_t kFramingTokens = 6;  // role and framing of a message of its own (as in the guard block)

size_t note_cost(const std::string& text, const TokenCounter& count) {
    return count(text) + count(kAck) + 2 * kFramingTokens;
}

// Index of the newest user message with text in the sent list, or npos
size_t newest_user_at(const std::vector<Message>& m, size_t from) {
    for (size_t i = m.size(); i-- > from;) {
        if (m[i].role == "user" && !m[i].content.empty()) return i;
    }
    return std::string::npos;
}

// A note is bound to a user message by its hash and by how many user messages with the same text came before it in the
// sent list after the head (a question that is asked twice is two different places)
uint64_t note_key(uint64_t hash, size_t ordinal) { return hash ^ (0x9E3779B97F4A7C15ULL * (ordinal + 1)); }

size_t user_with_key(const std::vector<Message>& m, size_t from, uint64_t key) {
    std::unordered_map<uint64_t, size_t> seen;
    for (size_t i = from; i < m.size(); i++) {
        if (m[i].role != "user") continue;
        const uint64_t h = hash_message(m[i]);
        if (note_key(h, seen[h]++) == key) return i;
    }
    return std::string::npos;
}

uint64_t key_at(const std::vector<Message>& m, size_t from, size_t index) {
    size_t ordinal = 0;
    const uint64_t h = hash_message(m[index]);
    for (size_t i = from; i < index; i++) {
        if (m[i].role == "user" && hash_message(m[i]) == h) ordinal++;
    }
    return note_key(h, ordinal);
}

void insert_note(std::vector<Message>& m, size_t at, const LedgerNote& n) {
    m.insert(m.begin() + static_cast<ptrdiff_t>(at),
             {Message{"user", n.text, "", {}}, Message{"assistant", kAck, "", {}}});
}

struct Stale {
    std::string old_id;
    const LedgerItem* now = nullptr;  // the active item that replaces it, null when it simply ended
};

// The item that an ended item stands for now: follows the chain of replacements to an active one
const LedgerItem* current_of(const Ledger& ledger, const LedgerItem* item) {
    for (size_t hops = 0; item && item->status == LedgerStatus::Superseded && hops < ledger.items().size(); hops++) {
        item = ledger.find(item->superseded_by);
    }
    return item && item->status == LedgerStatus::Active ? item : nullptr;
}

std::set<std::string> already_retired(const std::vector<LedgerNote>& notes) {
    std::set<std::string> out;
    for (const auto& n : notes) out.insert(n.replaced.begin(), n.replaced.end());
    return out;
}

// Items that the head, the guard block or a note shows and that the ledger has replaced or resolved since
std::vector<Stale> stale_items(const Ledger& ledger, const Compacted& r, const Frozen& head) {
    std::vector<std::string> shown = head.valid() ? head.ledger_ids : std::vector<std::string>{};
    for (const auto& id : shown_ids(r.shape.guard_text)) shown.push_back(id);
    for (const auto& n : r.shape.notes) shown.insert(shown.end(), n.ids.begin(), n.ids.end());
    const std::set<std::string> done = already_retired(r.shape.notes);
    std::vector<Stale> out;
    std::set<std::string> seen;
    for (const auto& id : shown) {
        const LedgerItem* it = ledger.find(id);
        if (!it || it->status == LedgerStatus::Active || done.contains(id) || !seen.insert(id).second) continue;
        out.push_back({id, current_of(ledger, it)});
    }
    return out;
}

// What one request works with: the result so far and the head it sends (the frozen one of the session when this
// request did not build a new head)
struct NoteEnv {
    const Compacted& r;
    const Frozen& head;
    const CompactParams& p;
    const TokenCounter& count;
};

size_t room_of(const NoteEnv& e) {
    const Compacted& r = e.r;
    const CompactParams& p = e.p;
    size_t used = e.head.valid() ? e.head.ledger_tokens : 0;
    used += r.shape.guard_tokens + notes_reserved_tokens(r.shape);
    const size_t whole = ledger_budget_tokens(effective_ctx(p));
    return whole > used ? whole - used : 0;
}

size_t count_framing(const NoteEnv& e) { return e.count(kHeader) + 2 * kFramingTokens; }

std::string without_newline(std::string s) {
    if (s.ends_with('\n')) s.pop_back();
    return s;
}

// What the note says about one stale item
std::string stale_line(const Stale& s, bool new_is_shown) {
    if (!s.now) return "- " + s.old_id + " no longer applies\n";
    if (new_is_shown) return "- " + s.old_id + " no longer applies; " + s.now->id + " is current\n";
    return without_newline(ledger_guard_line(*s.now)) + " [replaces " + s.old_id + "]\n";
}

// Notes that show a stale item are dropped when their replacement does not fit
void drop_notes_showing(Compacted& r, const std::vector<Stale>& stale) {
    auto& notes = r.shape.notes;
    notes.erase(std::remove_if(notes.begin(), notes.end(),
                               [&](const LedgerNote& n) {
                                   return std::any_of(stale.begin(), stale.end(), [&](const Stale& s) {
                                       return std::find(n.ids.begin(), n.ids.end(), s.old_id) != n.ids.end();
                                   });
                               }),
                notes.end());
}

// Ids that the head, the guard block or a note shows. The client's own copy of a sentence does not count, because it
// carries no id that a note could refer to
std::vector<std::string> ids_on_show(const NoteEnv& e) {
    std::vector<std::string> out = e.head.valid() ? e.head.ledger_ids : std::vector<std::string>{};
    for (const auto& id : shown_ids(e.r.shape.guard_text)) out.push_back(id);
    for (const auto& n : e.r.shape.notes) out.insert(out.end(), n.ids.begin(), n.ids.end());
    return out;
}

std::vector<const LedgerItem*> candidates(const Ledger& ledger, const std::string& norm,
                                          const std::vector<std::string>& taken) {
    std::vector<const LedgerItem*> out;
    for (const auto& it : ledger.items()) {
        const bool guarded = it.kind != LedgerKind::FileState;
        if (it.status != LedgerStatus::Active || !guarded || item_in_prompt(it, norm)) continue;
        if (std::find(taken.begin(), taken.end(), it.id) == taken.end()) out.push_back(&it);
    }
    return out;
}

LedgerNote build_note(uint64_t at, const Ledger& ledger, const std::vector<Stale>& stale, const NoteEnv& e,
                      const std::string& request) {
    const Compacted& r = e.r;
    const TokenCounter& count = e.count;
    const CompactParams& p = e.p;
    LedgerNote note;
    note.at = at;
    const std::string norm = prompt_match_text(r.msgs);
    const std::vector<std::string> on_show = ids_on_show(e);
    size_t room = room_of(e);
    const size_t header = count(kHeader) + 2 * kFramingTokens + count(kAck);
    std::string body;
    size_t used = header;
    const auto add = [&](const std::string& line) {
        const size_t cost = count(line);
        if (used + cost > room) return false;
        used += cost;
        body += line;
        return true;
    };
    for (const auto& s : stale) {
        const bool shown = s.now && std::find(on_show.begin(), on_show.end(), s.now->id) != on_show.end();
        if (!add(stale_line(s, shown))) continue;
        note.replaced.push_back(s.old_id);
        if (s.now && !shown) note.ids.push_back(s.now->id);
    }
    const std::vector<const LedgerItem*> cands = candidates(ledger, norm, note.ids);
    for (const LedgerItem* it : fitting_items(cands, request, p.recall_cover, 2)) {
        if (add(ledger_guard_line(*it))) note.ids.push_back(it->id);
    }
    if (body.empty()) return note;
    note.text = kHeader + body;
    note.tokens = note_cost(note.text, count);
    return note;
}

// Stored notes go in first, from the back so that indices stay valid
void insert_stored(Compacted& r, size_t body) {
    std::vector<std::pair<size_t, const LedgerNote*>> at_index;
    for (const auto& n : r.shape.notes) {
        if (!n.text.empty()) at_index.emplace_back(user_with_key(r.msgs, body, n.at), &n);
    }
    std::sort(at_index.begin(), at_index.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& [j, n] : at_index) {
        insert_note(r.msgs, j, *n);
        r.prompt_tokens += n->tokens;
    }
}

// No room for what has to be said about the stale items: the notes that show them go, and the history is recomputed
void drop_without_room(Compacted& r, const std::vector<Stale>& stale, const NoteEnv& env) {
    size_t need = count_framing(env);
    for (const auto& s : stale) need += env.count(stale_line(s, false));
    if (!stale.empty() && need > room_of(env)) drop_notes_showing(r, stale);
}

}  // namespace

size_t notes_reserved_tokens(const ShapeState& st) {
    size_t n = 0;
    for (const auto& note : st.notes) n += note.tokens;
    return n;
}

void apply_notes(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p,
                 const TokenCounter& count) {
    ShapeState& st = r.shape;
    const NoteEnv env{r, r.fresh ? r.frozen : snap.frozen, p, count};
    const size_t body = body_start(r.msgs);
    const bool applies = r.rewritten || snap.history_replaced || snap.client_resume;
    if (r.guard_event || !applies || body >= r.msgs.size()) {
        st.notes.clear();
        return;
    }
    // Notes whose message is gone (the client changed its history) are dropped
    std::erase_if(st.notes,
                  [&](const LedgerNote& n) { return user_with_key(r.msgs, body, n.at) == std::string::npos; });

    const size_t newest = newest_user_at(r.msgs, body);
    const bool open = newest != std::string::npos && newest > body && r.msgs[newest - 1].role != "user";
    const uint64_t at = open ? key_at(r.msgs, body, newest) : 0;
    const bool judged = std::any_of(st.notes.begin(), st.notes.end(), [&](const LedgerNote& n) { return n.at == at; });
    Ledger ledger;
    std::vector<Stale> stale;
    const bool create = open && !judged;
    if (create) {
        ledger = guard_ledger(snap, msgs);
        stale = stale_items(ledger, r, env.head);
        drop_without_room(r, stale, env);
    }
    insert_stored(r, body);
    if (!create) return;
    LedgerNote note = build_note(at, ledger, stale, env, current_request(msgs));
    if (!note.text.empty()) {
        const size_t j = user_with_key(r.msgs, body, at);
        insert_note(r.msgs, j, note);
        r.prompt_tokens += note.tokens;
        r.rewritten = true;
    }
    st.notes.push_back(std::move(note));
}

}  // namespace tona::context
