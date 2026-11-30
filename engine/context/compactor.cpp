#include "context/compactor.h"

#include <algorithm>
#include <fstream>
#include <numeric>

#include "context/summary.h"

namespace tona::context {

namespace {

std::string join_text(const std::vector<Message>& msgs, size_t first, size_t last, size_t chars) {
    std::string s;
    for (size_t i = first; i < last && i < msgs.size(); i++) s += transcript(msgs[i], chars);
    return s;
}

// First message of the verbatim tail: the earliest section start whose tail fits the budget, never before `floor`
// (the cut of the frozen head) and never later than the start of the newest section
size_t tail_start(const Snapshot& snap, size_t budget, size_t floor) {
    size_t cut = snap.sections.back().first, used = snap.sections.back().tokens;
    for (size_t i = snap.sections.size() - 1; i-- > 0;) {
        if (used + snap.sections[i].tokens > budget || snap.sections[i].first < floor) break;
        used += snap.sections[i].tokens;
        cut = snap.sections[i].first;
    }
    return cut;
}

std::string relevance_query(const std::vector<Message>& msgs, size_t from) {
    std::string q;
    size_t n = 0;
    for (size_t i = msgs.size(); i-- > from && n < 6; n++) q.insert(0, transcript(msgs[i], 600));
    return clip(q, 4000);
}

struct Entry {
    size_t section = 0;
    std::string text;
    size_t tokens = 0;
    bool digest = false;
};

Entry make_entry(const Snapshot& snap, const std::vector<Message>& msgs, size_t s, const TokenCounter& count) {
    const Section& sec = snap.sections[s];
    Entry e;
    e.section = s;
    const auto it = snap.summaries.find(sec.key);
    std::string body;
    if (it != snap.summaries.end()) {
        body = it->second.text;
    } else {
        const std::vector<Message> part(msgs.begin() + (ptrdiff_t)sec.first, msgs.begin() + (ptrdiff_t)sec.last);
        body = digest(part), e.digest = true;
    }
    e.text = "### Section " + std::to_string(s + 1) +
             (it != snap.summaries.end() && !it->second.scope.empty() ? " (" + it->second.scope + ")" : "") + "\n" +
             body + "\n";
    e.tokens = count(e.text);
    return e;
}

// One JSON line per candidate: what the ranking saw and whether the selection kept it (the data the weights are fitted
// on, tools/compaction/fit_weights.py)
void dump_features(const std::string& path, const Snapshot& snap, const std::vector<RankedSection>& ranked,
                   const std::vector<Candidate>& cands, const std::vector<size_t>& chosen) {
    std::ofstream out(path, std::ios::app);
    for (const auto& r : ranked) {
        const Section& sec = snap.sections[r.section];
        const size_t c = (size_t)(std::find_if(cands.begin(), cands.end(),
                                               [&](const Candidate& x) { return x.section == r.section; }) -
                                  cands.begin());
        const server::json j = {{"end", snap.hashes.size()},
                                {"first", sec.first},
                                {"last", sec.last},
                                {"tokens", sec.tokens},
                                {"relevance", r.relevance},
                                {"age", r.age},
                                {"trending", r.trending},
                                {"importance", r.f.importance},
                                {"stale", r.f.stale},
                                {"refetch", r.f.refetch},
                                {"open", r.f.open},
                                {"rating", cands[c].rating},
                                {"chosen", std::find(chosen.begin(), chosen.end(), c) != chosen.end()}};
        out << j.dump() << "\n";
    }
}

std::vector<size_t> select_entries(const Snapshot& snap, const std::vector<Message>& msgs,
                                   const std::vector<Entry>& entries, const CompactParams& p, size_t budget) {
    std::vector<size_t> chosen;
    if (!p.ranking) {  // newest first
        size_t used = 0;
        for (size_t i = entries.size(); i-- > 0;)
            if (used + entries[i].tokens <= budget) used += entries[i].tokens, chosen.push_back(i);
    } else {
        const HistoryIndex index(msgs, snap.sections);
        std::vector<Candidate> cands;
        for (const auto& e : entries) {
            const Section& sec = snap.sections[e.section];
            Candidate c;
            c.section = e.section, c.summary = e.text, c.tokens = e.tokens;
            c.items = anchors(clip_middle(join_text(msgs, sec.first, sec.last, 4000), 30000, 10000), 40);
            c.was_selected =
                std::find(snap.frozen.keys.begin(), snap.frozen.keys.end(), sec.key) != snap.frozen.keys.end();
            c.f = index.features(e.section);
            if (const auto it = snap.summaries.find(sec.key); it != snap.summaries.end() && it->second.rating > 0)
                c.rating = (it->second.rating - 1) / 4.0;
            cands.push_back(std::move(c));
        }
        const auto ranked =
            rank_sections(msgs, snap.sections, cands, relevance_query(msgs, snap.sections.back().first), p.weights);
        for (const size_t c : select_by_value(ranked, cands, budget, p.weights)) chosen.push_back(c);
        if (!p.dump_features.empty()) dump_features(p.dump_features, snap, ranked, cands, chosen);
    }
    std::sort(chosen.begin(), chosen.end());  // chronological
    return chosen;
}

std::string context_text(const Evergreen& ev, const std::string& review, const std::string& overview,
                         const std::vector<Entry>& entries, const std::vector<size_t>& chosen, size_t left_out) {
    std::string t =
        "[Context compacted by the engine. The conversation before this point was replaced by the notes below. "
        "The latest turns follow unchanged.]\n\n";
    if (!review.empty()) t += "## Session overview, written at this compaction\n" + review + "\n\n";
    if (!ev.empty()) t += "## Standing context\n" + ev.render() + "\n";
    if (!overview.empty()) t += "## Overview of all earlier work\n" + overview + "\n\n";
    t += "## Earlier work, oldest first\n";
    for (const size_t i : chosen) t += entries[i].text;
    if (left_out) t += "\n(" + std::to_string(left_out) + " older sections are not listed.)\n";
    return t;
}

Frozen build_frozen(const Snapshot& snap, const std::vector<Message>& msgs, size_t cut, const std::string& text,
                    const std::vector<uint64_t>& keys) {
    Frozen f;
    f.cut = cut, f.keys = keys;
    const size_t body = body_start(msgs);
    f.head.assign(msgs.begin(), msgs.begin() + (ptrdiff_t)body);
    f.head.push_back({"user", text, "", {}});
    f.head_tokens = std::accumulate(snap.tokens.begin(), snap.tokens.begin() + (ptrdiff_t)cut, size_t{0});
    return f;
}

constexpr const char* kAck = "Understood. I continue from these notes.";

// System messages, the context message, the recalled block if there is one, then the verbatim tail. Acknowledgements
// keep the roles alternating; the first one is the same with and without a recalled block, so the cache holds up to it.
std::vector<Message> assemble(const Frozen& f, const Recalled& rec, const std::vector<Message>& msgs) {
    std::vector<Message> out = f.head;
    const bool tail_user = f.cut < msgs.size() && msgs[f.cut].role == "user";
    if (!rec.text.empty()) {
        out.push_back({"assistant", kAck, "", {}});
        out.push_back({"user", rec.text, "", {}});
        if (tail_user) out.push_back({"assistant", "Noted. I use them for the current request.", "", {}});
    } else if (tail_user) {
        out.push_back({"assistant", kAck, "", {}});
    }
    out.insert(out.end(), msgs.begin() + (ptrdiff_t)f.cut, msgs.end());
    return out;
}

size_t head_cost(const Frozen& f, const Recalled& rec, const TokenCounter& count) {
    size_t n = 40 + rec.tokens;  // acknowledgements
    for (const auto& m : f.head) n += 6 + count(m.content);
    return n;
}

// A section that can come back: its original messages (in the request or in the archive), terms and summary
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
        if (t == snap.terms->end() || std::find(rk.begin(), rk.end(), key) != rk.end()) return;
        out.push_back({key, &t->second, first, n, std::move(summary)});
    };
    for (const auto& sec : snap.sections) {
        if (!sec.closed || sec.first < body || sec.last > cut) continue;
        const auto it = snap.summaries.find(sec.key);
        add(sec.key, &msgs[sec.first], sec.last - sec.first, it == snap.summaries.end() ? "" : it->second.text);
    }
    if (snap.archive)
        for (const auto& e : *snap.archive) add(e.key, e.msgs.data(), e.msgs.size(), e.summary);
    return out;
}

std::string current_request(const std::vector<Message>& msgs) {
    size_t from = msgs.size();
    while (from > 0 && !(msgs[from - 1].role == "user" && !msgs[from - 1].content.empty())) from--;
    std::string q;
    for (size_t i = from > 0 ? from - 1 : 0; i < msgs.size(); i++) q += transcript(msgs[i], 800);
    return clip(q, 3000);
}

// The original text of a section if it fits the cap, else its summary, else the clipped original
std::string recall_text(const RecallCand& c, size_t cap_tokens, const TokenCounter& count) {
    std::string orig;
    for (size_t i = 0; i < c.n; i++) orig += transcript(c.first[i], 1500);
    if (count(orig) <= cap_tokens) return "### Earlier section (original text)\n" + orig + "\n";
    if (!c.summary.empty()) return "### Earlier section (summary)\n" + c.summary + "\n";
    return "### Earlier section (clipped)\n" + clip_middle(orig, cap_tokens * 2, cap_tokens) + "\n";
}

// Brings back the sections that cover the current request; the block only grows until the next compaction
Recalled update_recall(const Snapshot& snap, const std::vector<Message>& msgs, size_t cut, const CompactParams& p,
                       const TokenCounter& count) {
    Recalled rec = snap.recalled;
    const size_t budget = (size_t)(p.recall_frac * (double)p.n_ctx);
    const auto cands = recall_candidates(snap, msgs, cut);
    std::vector<const std::vector<std::string>*> docs;
    docs.reserve(cands.size());
    for (const auto& c : cands) docs.push_back(c.terms);
    const auto hits = recall_hits(docs, current_request(msgs), p.recall_cover, 2);
    size_t added = 0;
    for (const auto& h : hits) {
        if (added >= p.recall_sections || rec.tokens >= budget) break;
        const std::string t = recall_text(cands[h.cand], std::max<size_t>(budget / p.recall_sections, 1), count);
        const size_t n = count(t);
        if (rec.tokens + n > budget) continue;
        if (rec.text.empty()) rec.text = "[Recalled context: earlier work that relates to the current request]\n\n";
        rec.text += t, rec.tokens += n, rec.keys.push_back(cands[h.cand].key), added++;
    }
    return rec;
}

// The part of a new compaction after the cut is known: choose the sections, build and apply the head
bool compact_fresh(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p,
                   const TokenCounter& count, size_t cut) {
    const size_t body = body_start(msgs);
    std::vector<Entry> entries;
    for (size_t s = 0; s < snap.sections.size() && snap.sections[s].last <= cut; s++)
        if (snap.sections[s].first >= body) entries.push_back(make_entry(snap, msgs, s, count));
    if (entries.empty()) return false;
    const size_t budget = (size_t)(p.summary_frac * (double)p.n_ctx);
    const size_t ev_tokens = count(snap.evergreen.render());
    // The overview takes at most its share of the budget; it is cut to that size, never allowed to push sections out
    std::string overview = p.digest_frac > 0 ? snap.digest : "";
    const size_t digest_cap = (size_t)(p.digest_frac * (double)budget);
    if (!overview.empty() && count(overview) > digest_cap) overview = clip(overview, digest_cap * 3);
    std::string review = p.review_tokens > 0 ? snap.review : "";
    if (!review.empty() && count(review) > p.review_tokens) review = clip(review, p.review_tokens * 3);
    const size_t fixed = ev_tokens + (overview.empty() ? 0 : count(overview)) + (review.empty() ? 0 : count(review));
    const auto chosen = select_entries(snap, msgs, entries, p, budget > fixed ? budget - fixed : 0);
    std::vector<uint64_t> keys;
    keys.reserve(chosen.size());
    for (const size_t i : chosen) keys.push_back(snap.sections[entries[i].section].key);
    const std::string text =
        context_text(snap.evergreen, review, overview, entries, chosen, entries.size() - chosen.size());
    r.frozen = build_frozen(snap, msgs, cut, text, keys);
    r.msgs = assemble(r.frozen, Recalled{}, msgs);
    r.rewritten = r.fresh = true;
    r.sections_old = entries.size(), r.sections_kept = chosen.size();
    r.digests = (size_t)std::count_if(chosen.begin(), chosen.end(), [&](size_t i) { return entries[i].digest; });
    return true;
}

// Without a frozen head (no compaction yet, or the harness rewrote its history) the system messages are the head, so
// sections of the archive can still come back
Frozen system_head(const Snapshot& snap, const std::vector<Message>& msgs) {
    Frozen f;
    f.cut = body_start(msgs);
    f.head.assign(msgs.begin(), msgs.begin() + (ptrdiff_t)f.cut);
    f.head_tokens = std::accumulate(snap.tokens.begin(), snap.tokens.begin() + (ptrdiff_t)f.cut, size_t{0});
    return f;
}

// Applies the frozen head and the recalled block to r; false if the request stays as it came
bool apply_head(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p,
                const TokenCounter& count) {
    const bool frozen = snap.frozen.valid() && snap.frozen.cut <= msgs.size();
    const bool archived = (snap.archive && !snap.archive->empty()) || !snap.recalled.keys.empty();
    if (!frozen && !(p.recall && archived)) return false;
    const Frozen f = frozen ? snap.frozen : system_head(snap, msgs);
    r.recalled = p.recall ? update_recall(snap, msgs, f.cut, p, count) : snap.recalled;
    r.recall_changed = r.recalled.keys.size() != snap.recalled.keys.size();
    if (!frozen && r.recalled.keys.empty()) return false;
    r.msgs = assemble(f, r.recalled, msgs);
    r.rewritten = true;
    r.prompt_tokens = r.prompt_tokens - std::min(r.prompt_tokens, f.head_tokens) + head_cost(f, r.recalled, count);
    return true;
}

}  // namespace

Compacted compact(const Snapshot& snap, const std::vector<Message>& msgs, size_t overhead_tokens,
                  const CompactParams& p, const TokenCounter& count) {
    Compacted r;
    r.msgs = msgs;
    r.prompt_tokens = overhead_tokens + std::accumulate(snap.tokens.begin(), snap.tokens.end(), size_t{0});
    const size_t all = r.prompt_tokens - overhead_tokens;
    const bool frozen = apply_head(r, snap, msgs, p, count) && snap.frozen.valid() && snap.frozen.cut <= msgs.size();
    if (snap.sections.size() < 2 || (double)r.prompt_tokens <= p.trigger * (double)p.n_ctx) return r;
    const size_t body = body_start(msgs);
    const size_t cut = tail_start(snap, (size_t)(p.tail_frac * (double)p.n_ctx), frozen ? snap.frozen.cut : body);
    if (cut <= body || cut >= msgs.size() || (frozen && cut <= snap.frozen.cut)) return r;
    const bool had_recall = !snap.recalled.keys.empty();
    if (!compact_fresh(r, snap, msgs, p, count, cut)) return r;
    r.recalled = Recalled{};
    r.recall_changed = had_recall;
    const size_t head_all = std::accumulate(snap.tokens.begin(), snap.tokens.begin() + (ptrdiff_t)cut, size_t{0});
    r.prompt_tokens = overhead_tokens + all - head_all + head_cost(r.frozen, r.recalled, count);
    return r;
}

}  // namespace tona::context
