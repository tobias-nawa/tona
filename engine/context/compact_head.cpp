// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/compact_head.h"

#include <algorithm>
#include <numeric>

#include "context/compact_passage.h"
#include "context/extractor.h"
#include "context/summary.h"
#include "context/tool_digest.h"

namespace tona::context {

namespace {

constexpr const char* kAck = "Understood. I will continue from this active ledger and compacted context.";
constexpr const char* kRecallHeader = "[Recalled context: earlier work relevant to the current request]\n\n";

std::string join_text(const std::vector<Message>& msgs, size_t first, size_t last, size_t chars) {
    std::string out;
    for (size_t i = first; i < last && i < msgs.size(); i++) out += transcript(msgs[i], chars);
    return out;
}

}  // namespace

size_t tail_start(const Snapshot& snap, const std::vector<Message>& msgs, size_t budget, size_t floor) {
    size_t cut = snap.sections.back().first;
    size_t used = snap.sections.back().tokens;
    for (size_t i = snap.sections.size() - 1; i-- > 0;) {
        if (used + snap.sections[i].tokens > budget || snap.sections[i].first < floor) break;
        used += snap.sections[i].tokens;
        cut = snap.sections[i].first;
    }
    return align_tail_cut(msgs, cut, floor);
}

namespace {

std::string relevance_query(const std::vector<Message>& msgs, size_t from) {
    std::string q;
    size_t n = 0;
    for (size_t i = msgs.size(); i-- > from && n < 6; n++) q.insert(0, transcript(msgs[i], 600));
    return clip(q, 4000);
}

// Builds an up-to-date ledger including any unextracted (e.g. open tail) sections so recent reversals immediately
// supersede older items and scrub stale lines from older summaries.
Ledger effective_ledger(const Snapshot& snap, const std::vector<Message>& msgs) {
    Ledger out = snap.ledger;
    for (size_t idx = 0; idx < snap.sections.size(); idx++) {
        const Section& sec = snap.sections[idx];
        if (snap.extracted.contains(sec.key)) continue;
        const std::vector<Message> part(msgs.begin() + static_cast<ptrdiff_t>(sec.first),
                                        msgs.begin() + static_cast<ptrdiff_t>(sec.last));
        extract_section(part, static_cast<int>(idx) + 1, out);
    }
    return out;
}

struct Entry {
    size_t section = 0;
    std::string text;
    size_t tokens = 0;
    bool digest = false;
};

Entry make_entry(const Snapshot& snap, const std::vector<Message>& msgs, size_t s,
                 const std::unordered_map<std::string, std::string>& sup_anchors, const TokenCounter& count) {
    const Section& sec = snap.sections[s];
    Entry e;
    e.section = s;
    const auto it = snap.summaries.find(sec.key);
    std::string body;
    if (it != snap.summaries.end() && !it->second.text.empty()) {
        body = it->second.text;
    } else {
        const std::vector<Message> part(msgs.begin() + static_cast<ptrdiff_t>(sec.first),
                                        msgs.begin() + static_cast<ptrdiff_t>(sec.last));
        body = digest(part);
        e.digest = true;
    }
    body = scrub_superseded(body, sup_anchors);
    e.text = "### Section " + std::to_string(s + 1) +
             (it != snap.summaries.end() && !it->second.scope.empty() ? " (" + it->second.scope + ")" : "") + "\n" +
             body + "\n";
    e.tokens = count(e.text);
    return e;
}

std::vector<size_t> select_entries(const Snapshot& snap, const std::vector<Message>& msgs,
                                   const std::vector<Entry>& entries, const Ledger& ledger, const CompactParams& p,
                                   size_t budget) {
    std::vector<size_t> chosen;
    if (!p.ranking) {
        size_t used = 0;
        for (size_t i = entries.size(); i-- > 0;) {
            if (used + entries[i].tokens <= budget) {
                used += entries[i].tokens;
                chosen.push_back(i);
            }
        }
    } else {
        const HistoryIndex index(msgs, snap.sections, ledger.superseded_sections(), snap.scans.get());
        std::vector<Candidate> cands;
        cands.reserve(entries.size());
        for (const auto& e : entries) {
            const Section& sec = snap.sections[e.section];
            Candidate c;
            c.section = e.section;
            c.summary = e.text;
            c.tokens = e.tokens;
            c.items = anchors(clip_middle(join_text(msgs, sec.first, sec.last, 4000), 24000, 8000), 40);
            c.was_selected =
                std::find(snap.frozen.keys.begin(), snap.frozen.keys.end(), sec.key) != snap.frozen.keys.end();
            c.f = index.features(e.section);
            cands.push_back(std::move(c));
        }
        const auto ranked =
            rank_sections(msgs, snap.sections, cands, relevance_query(msgs, snap.sections.back().first), p.weights);
        chosen = select_by_value(ranked, cands, budget, p.weights);
    }
    std::sort(chosen.begin(), chosen.end());
    return chosen;
}

std::string context_text(const std::string& rendered_ledger, const std::vector<Entry>& entries,
                         const std::vector<size_t>& chosen, size_t left_out) {
    std::string out =
        "[Context compacted by Lookback v2. Only currently active rules, decisions, facts, and file states appear "
        "below; superseded items are excluded. Recent turns follow verbatim.]\n\n";
    if (!rendered_ledger.empty()) out += "## Active ledger\n" + rendered_ledger + "\n";
    if (!chosen.empty()) {
        out += "## Earlier sections (oldest first)\n";
        for (const size_t i : chosen) out += entries[i].text;
    }
    if (left_out > 0) out += "\n(" + std::to_string(left_out) + " older sections omitted.)\n";
    return out;
}

// The newest user message when a compaction cut falls behind it (the cut is inside the turn in progress), else none.
const Message* kept_request(const std::vector<Message>& msgs, size_t body, size_t cut) {
    for (size_t i = cut; i-- > body;) {
        if (msgs[i].role != "user" || msgs[i].content.empty()) continue;
        for (size_t j = cut; j < msgs.size(); j++)
            if (msgs[j].role == "user" && !msgs[j].content.empty()) return nullptr;
        return &msgs[i];
    }
    return nullptr;
}

Frozen build_frozen(const Snapshot& snap, const std::vector<Message>& msgs, size_t cut, const std::string& text,
                    const std::vector<uint64_t>& keys) {
    Frozen f;
    f.cut = cut;
    f.prefix = prefix_hash(snap.hashes, cut);
    f.keys = keys;
    const size_t body = body_start(msgs);
    f.head.assign(msgs.begin(), msgs.begin() + static_cast<ptrdiff_t>(body));
    f.head.push_back({"user", text, "", {}});
    // The request being worked on stays verbatim after the summary; call and result pairs follow from the cut
    if (const Message* req = kept_request(msgs, body, cut)) {
        f.head.push_back({"assistant", kAck, "", {}});
        f.head.push_back(*req);
    }
    f.head_tokens = std::accumulate(snap.tokens.begin(), snap.tokens.begin() + static_cast<ptrdiff_t>(cut), size_t{0});
    return f;
}

// The recalled block sits before the user turn that was newest when the recall last changed (`anchor`), so the verbatim
// messages before it keep their position when the block is added: only the tail after the anchor is recomputed.
std::vector<Message> assemble(const Frozen& f, const Recalled& rec, const std::vector<Message>& msgs, size_t anchor) {
    std::vector<Message> out = f.head;
    // A system head needs no turn between it and the first user message: without the ack that message keeps its place
    const bool tail_user =
        f.cut < msgs.size() && msgs[f.cut].role == "user" && !(!f.head.empty() && f.head.back().role == "system");
    const bool inner = !rec.text.empty() && anchor > f.cut && anchor < msgs.size();
    if (!rec.text.empty() && !inner) {
        out.push_back({"assistant", kAck, "", {}});
        out.push_back({"user", rec.text, "", {}});
        if (tail_user) out.push_back({"assistant", "Noted. I will use the recalled context.", "", {}});
    } else if (tail_user) {
        out.push_back({"assistant", kAck, "", {}});
    }
    const size_t mid = inner ? anchor : msgs.size();
    out.insert(out.end(), msgs.begin() + static_cast<ptrdiff_t>(f.cut), msgs.begin() + static_cast<ptrdiff_t>(mid));
    if (inner) {
        out.push_back({"user", rec.text, "", {}});
        out.push_back({"assistant", "Noted. I will use the recalled context.", "", {}});
        out.insert(out.end(), msgs.begin() + static_cast<ptrdiff_t>(mid), msgs.end());
    }
    return out;
}

size_t newest_user(const std::vector<Message>& msgs) {
    for (size_t i = msgs.size(); i-- > 0;) {
        if (msgs[i].role == "user" && !msgs[i].content.empty()) return i;
    }
    return 0;
}

// Index of the anchor message in the client's list, 0 when the block sits right after the head.
size_t resolve_anchor(const ShapeState& st, const Snapshot& snap, const std::vector<Message>& msgs, size_t cut) {
    if (st.recall_at <= kRecallAfterHead) return 0;
    for (size_t i = std::max<size_t>(cut, 1); i < msgs.size() && i < snap.hashes.size(); i++) {
        if (snap.hashes[i] == st.recall_at && msgs[i].role == "user") return i;
    }
    return 0;
}

}  // namespace

size_t head_cost(const Frozen& f, const Recalled& rec, const TokenCounter& count) {
    size_t n = 40 + rec.tokens;
    for (const auto& m : f.head) n += 6 + count(m.content);
    return n;
}

namespace {

struct RecallCand {
    uint64_t key = 0;
    const std::vector<std::string>* terms = nullptr;
    const Message* first = nullptr;
    size_t n = 0;
    std::string summary;
};

std::vector<RecallCand> recall_candidates(const Snapshot& snap, const std::vector<Message>& msgs, size_t cut) {
    std::vector<RecallCand> out;
    const size_t body = body_start(msgs);
    const auto add = [&](uint64_t key, const Message* first, size_t n, std::string summary) {
        if (!snap.terms) return;
        const auto t = snap.terms->find(key);
        const auto& rk = snap.recalled.keys;
        const auto& lv = snap.recalled.live;  // passages are chosen again for every request
        const bool settled =
            std::find(rk.begin(), rk.end(), key) != rk.end() && std::find(lv.begin(), lv.end(), key) == lv.end();
        if (t == snap.terms->end() || settled) return;
        out.push_back({key, &t->second, first, n, std::move(summary)});
    };
    for (const auto& sec : snap.sections) {
        if (!sec.closed || sec.first < body || sec.last > cut) continue;
        const auto it = snap.summaries.find(sec.key);
        add(sec.key, &msgs[sec.first], sec.last - sec.first, it == snap.summaries.end() ? "" : it->second.text);
    }
    if (snap.archive) {
        for (const auto& e : *snap.archive) add(e.key, e.msgs.data(), e.msgs.size(), e.summary);
    }
    return out;
}

std::string recall_text(const RecallCand& c, size_t cap_tokens,
                        const std::unordered_map<std::string, std::string>& sup_anchors, const TokenCounter& count) {
    std::string orig;
    for (size_t i = 0; i < c.n; i++) orig += transcript(c.first[i], 1500);
    orig = scrub_superseded(orig, sup_anchors);
    if (count(orig) <= cap_tokens) return "### Earlier section (verbatim)\n" + orig + "\n";
    if (!c.summary.empty()) return "### Earlier section (summary)\n" + scrub_superseded(c.summary, sup_anchors) + "\n";
    return "### Earlier section (clipped)\n" + clip_middle(orig, cap_tokens * 2, cap_tokens) + "\n";
}

// The recalled block without the passages of the earlier request
Recalled settled_part(const Recalled& r) {
    if (r.live.empty()) return r;
    Recalled s = r;
    s.text.resize(std::min(r.settled_chars, r.text.size()));
    s.tokens = r.settled_tokens;
    s.keys.erase(std::remove_if(s.keys.begin(), s.keys.end(),
                                [&](uint64_t k) { return std::find(r.live.begin(), r.live.end(), k) != r.live.end(); }),
                 s.keys.end());
    s.live.clear();
    return s;
}

std::string live_part(const Recalled& r) {
    return r.live.empty() ? std::string() : r.text.substr(std::min(r.settled_chars, r.text.size()));
}

// What one candidate brings back: the named passages of a long user text (live), else the section whole or clipped
struct RecallPart {
    std::string text;
    bool live = false;
};

RecallPart recall_part(const RecallCand& c, const PassageAsk& ask,
                       const std::unordered_map<std::string, std::string>& anchors, const CompactParams& p,
                       const RecallOptions& ro, const TokenCounter& count) {
    if (holds_long_user_text(c.first, c.n, ask.share_tokens, count)) {
        std::string t = recall_passages(c.first, c.n, ask, p, ro, count);
        if (!t.empty()) return {std::move(t), true};
    }
    return {recall_text(c, ask.share_tokens, anchors, count), false};
}

// The passages chosen for this request follow the settled text
void close_live(Recalled& rec, const std::string& live_text, size_t live_tokens) {
    if (rec.live.empty()) return;
    if (rec.text.empty()) rec.text = kRecallHeader;
    rec.settled_chars = rec.text.size();
    rec.settled_tokens = rec.tokens;
    rec.text += live_text;
    rec.tokens += live_tokens;
}

Recalled update_recall(const Snapshot& snap, const std::vector<Message>& msgs, size_t cut,
                       const std::unordered_map<std::string, std::string>& sup_anchors, const CompactParams& p,
                       const TokenCounter& count) {
    Recalled rec = settled_part(snap.recalled);
    const size_t budget = static_cast<size_t>(p.recall_frac * static_cast<double>(effective_ctx(p)));
    const size_t cap = std::max<size_t>(budget / p.recall_sections, 1);
    const auto cands = recall_candidates(snap, msgs, cut);
    std::vector<const std::vector<std::string>*> docs;
    docs.reserve(cands.size());
    for (const auto& c : cands) docs.push_back(c.terms);
    std::vector<std::vector<std::string>> requests;
    RecallOptions ro = recall_options(p);
    if (p.recall_request_weight) {
        requests = request_term_sets(msgs, p.recall_words, true);
        ro.requests = &requests;
    }
    const std::string request = current_request(msgs);
    auto hits = recall_hits(docs, request, p.recall_cover, 2, ro);
    std::vector<bool> is_long(cands.size());
    for (size_t i = 0; i < cands.size(); i++) is_long[i] = holds_long_user_text(cands[i].first, cands[i].n, cap, count);
    add_spread_hits(hits, docs, is_long, request, p, ro);
    size_t added = 0;
    std::string live_text;
    size_t live_tokens = 0;
    const auto long_left_init =
        static_cast<size_t>(std::count_if(hits.begin(), hits.end(), [&](const auto& h) { return is_long[h.cand]; }));
    size_t long_left = long_left_init;
    size_t whole_left = hits.size() - long_left_init;
    for (size_t at = 0; at < hits.size(); at++) {
        const bool long_text = is_long[hits[at].cand];
        (long_text ? long_left : whole_left)--;
        if (rec.tokens + live_tokens >= budget) break;
        if (!long_text && added >= p.recall_sections)
            continue;  // whole sections: a count of shares; pasted texts: the room
        const RecallCand& c = cands[hits[at].cand];
        // The room left is shared by the sections still to come (this one, the pasted texts after it, and as many whole
        // sections as the count still allows): one long text may use all of it, three get a third
        const size_t to_come =
            sections_to_come(long_text, long_left, whole_left, p.recall_sections - std::min(added, p.recall_sections));
        const size_t free_room = (budget - rec.tokens - live_tokens) / std::max<size_t>(to_come, 1);
        const RecallPart part = recall_part(c, {request, free_room, cap}, sup_anchors, p, ro, count);
        const size_t n = count(part.text);
        if (rec.tokens + live_tokens + n > budget) continue;
        if (part.live) {
            live_text += part.text;
            live_tokens += n;
            rec.live.push_back(c.key);
        } else {
            if (rec.text.empty()) rec.text = kRecallHeader;
            rec.text += part.text;
            rec.tokens += n;
        }
        rec.keys.push_back(c.key);
        added++;
    }
    close_live(rec, live_text, live_tokens);
    return rec;
}

}  // namespace

bool compact_fresh(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p,
                   const TokenCounter& count, size_t cut) {
    const size_t body = body_start(msgs);
    Ledger ledger = effective_ledger(snap, msgs);
    const auto sup_anchors = ledger.superseded_anchors();

    std::vector<Entry> entries;
    for (size_t s = 0; s < snap.sections.size() && snap.sections[s].last <= cut; s++) {
        if (snap.sections[s].first >= body) entries.push_back(make_entry(snap, msgs, s, sup_anchors, count));
    }
    if (entries.empty()) return false;

    // Continuous budget formula: active ledger gets up to 55% of summary_budget so tight 4K budgets keep every active
    // rule/decision without starving ranked sections. Tokens are counted: the bytes per token of the ledger's own text
    // decide how many bytes that is.
    const size_t eff_ctx = effective_ctx(p);
    const size_t summary_budget = static_cast<size_t>(p.summary_frac * static_cast<double>(eff_ctx));
    const size_t ledger_tokens_cap = summary_budget * 55 / 100;
    ledger.enforce_budget(ledger.byte_cap_for(ledger_tokens_cap, count));
    const std::string rendered_ledger = ledger.render(ledger.byte_cap_for(ledger_tokens_cap, count));
    const size_t ledger_tokens = count(rendered_ledger);
    const size_t section_budget = summary_budget > ledger_tokens ? summary_budget - ledger_tokens : 0;

    const auto chosen = select_entries(snap, msgs, entries, ledger, p, section_budget);
    std::vector<uint64_t> keys;
    keys.reserve(chosen.size());
    for (const size_t i : chosen) keys.push_back(snap.sections[entries[i].section].key);

    const std::string text = context_text(rendered_ledger, entries, chosen, entries.size() - chosen.size());
    r.frozen = build_frozen(snap, msgs, cut, text, keys);
    r.frozen.built_n_ctx = eff_ctx;
    r.frozen.ledger_tokens = ledger_tokens;
    r.frozen.ledger_ids = shown_ids(rendered_ledger);
    r.msgs = assemble(r.frozen, Recalled{}, msgs, 0);
    r.rewritten = true;
    r.fresh = true;
    r.sections_old = entries.size();
    r.sections_kept = chosen.size();
    r.digests =
        static_cast<size_t>(std::count_if(chosen.begin(), chosen.end(), [&](size_t i) { return entries[i].digest; }));
    return true;
}

namespace {

Frozen system_head(const Snapshot& snap, const std::vector<Message>& msgs) {
    Frozen f;
    f.cut = body_start(msgs);
    f.prefix = prefix_hash(snap.hashes, f.cut);
    f.head.assign(msgs.begin(), msgs.begin() + static_cast<ptrdiff_t>(f.cut));
    f.head_tokens =
        std::accumulate(snap.tokens.begin(), snap.tokens.begin() + static_cast<ptrdiff_t>(f.cut), size_t{0});
    return f;
}

// Decided once per recall change; later requests keep the position even when newer user turns exist.
void place_recall(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs, size_t cut) {
    if (r.recalled.keys.empty()) {
        r.shape.recall_at = 0;
    } else if (r.recall_changed || r.shape.recall_at == 0) {
        const size_t u = newest_user(msgs);
        r.shape.recall_at = u > cut && u < snap.hashes.size() ? snap.hashes[u] : kRecallAfterHead;
    }
}

}  // namespace

// The first recalled block goes before the newest user turn, so only that turn is computed again; a change of a block
// that is already there moves text from an older turn, and waits for the batch (`adopt`).
void take_recall(Compacted& r, const Snapshot& snap, Recalled next, bool adopt) {
    const auto settled_count = [](const Recalled& x) { return x.keys.size() - x.live.size(); };
    const bool changes = settled_count(next) != settled_count(snap.recalled);
    const bool live_changed = next.live != snap.recalled.live || live_part(next) != live_part(snap.recalled);
    r.recall_pending = changes && !adopt && !snap.recalled.keys.empty();
    if (r.recall_pending) {
        // The settled block waits for the batch; the passages follow this request at once
        Recalled keep = settled_part(snap.recalled);
        if (!next.live.empty()) {
            if (keep.text.empty()) keep.text = kRecallHeader;
            keep.settled_chars = keep.text.size();
            keep.settled_tokens = keep.tokens;
            keep.text += live_part(next);
            keep.tokens += next.tokens - next.settled_tokens;
            keep.live = next.live;
            keep.keys.insert(keep.keys.end(), next.live.begin(), next.live.end());
        }
        r.recalled = std::move(keep);
    } else {
        r.recalled = std::move(next);
    }
    r.recall_changed = (changes && !r.recall_pending) || live_changed;
}

bool apply_head(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p,
                const TokenCounter& count, bool adopt_recall) {
    const bool frozen = snap.frozen.valid() && snap.frozen.cut <= msgs.size();
    const bool archived = (snap.archive && !snap.archive->empty()) || !snap.recalled.keys.empty();
    if (!frozen && !(p.recall && archived)) return false;
    const Frozen f = frozen ? snap.frozen : system_head(snap, msgs);
    const auto sup_anchors = snap.ledger.superseded_anchors();
    take_recall(r, snap, p.recall ? update_recall(snap, msgs, f.cut, sup_anchors, p, count) : snap.recalled,
                adopt_recall);
    if (!frozen && r.recalled.keys.empty()) return false;
    place_recall(r, snap, msgs, f.cut);
    const size_t anchor = resolve_anchor(r.shape, snap, msgs, f.cut);
    r.recall_anchor = !r.recalled.text.empty() && anchor > f.cut && anchor < msgs.size() ? anchor : 0;
    r.msgs = assemble(f, r.recalled, msgs, anchor);
    r.rewritten = true;
    r.prompt_tokens = r.prompt_tokens - std::min(r.prompt_tokens, f.head_tokens) + head_cost(f, r.recalled, count);
    return true;
}

void recall_for_fresh(Compacted& c, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p,
                      const TokenCounter& count) {
    if (!p.recall) return;
    Snapshot none = snap;
    none.recalled = Recalled{};
    Recalled rec = update_recall(none, msgs, c.frozen.cut, snap.ledger.superseded_anchors(), p, count);
    if (rec.keys.empty()) return;
    c.recalled = std::move(rec);
    c.recall_changed = true;
    place_recall(c, snap, msgs, c.frozen.cut);
    const size_t anchor = resolve_anchor(c.shape, snap, msgs, c.frozen.cut);
    c.recall_anchor = anchor > c.frozen.cut && anchor < msgs.size() ? anchor : 0;
    c.msgs = assemble(c.frozen, c.recalled, msgs, anchor);
}

}  // namespace tona::context
