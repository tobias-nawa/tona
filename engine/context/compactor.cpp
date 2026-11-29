#include "context/compactor.h"

#include <algorithm>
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
    for (size_t i = msgs.size(); i-- > from && n < 6; n++) q = transcript(msgs[i], 600) + q;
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
    e.text = "### Section " + std::to_string(s + 1) + "\n" + body + "\n";
    e.tokens = count(e.text);
    return e;
}

std::vector<size_t> select_entries(const Snapshot& snap, const std::vector<Message>& msgs,
                                   const std::vector<Entry>& entries, const CompactParams& p, size_t budget) {
    std::vector<Candidate> cands;
    for (const auto& e : entries) {
        const Section& sec = snap.sections[e.section];
        Candidate c;
        c.section = e.section, c.summary = e.text;
        c.items = anchors(clip_middle(join_text(msgs, sec.first, sec.last, 4000), 30000, 10000), 40);
        c.was_selected = std::find(snap.frozen.keys.begin(), snap.frozen.keys.end(), sec.key) != snap.frozen.keys.end();
        cands.push_back(std::move(c));
    }
    std::vector<size_t> order;  // indices into entries, best first
    if (p.ranking) {
        const auto ranked =
            rank_sections(msgs, snap.sections, cands, relevance_query(msgs, snap.sections.back().first), p.weights);
        for (const auto& r : ranked)
            for (size_t i = 0; i < entries.size(); i++)
                if (entries[i].section == r.section) order.push_back(i);
    } else {
        order.resize(entries.size());
        std::iota(order.rbegin(), order.rend(), 0);  // newest first
    }
    std::vector<size_t> chosen;
    size_t used = 0;
    for (const size_t i : order)
        if (used + entries[i].tokens <= budget) used += entries[i].tokens, chosen.push_back(i);
    std::sort(chosen.begin(), chosen.end());  // chronological
    return chosen;
}

std::string context_text(const Evergreen& ev, const std::vector<Entry>& entries, const std::vector<size_t>& chosen,
                         size_t left_out) {
    std::string t =
        "[Context compacted by the engine. The conversation before this point was replaced by the notes below. "
        "The latest turns follow unchanged.]\n\n";
    if (!ev.empty()) t += "## Standing context\n" + ev.render() + "\n";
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
    if (msgs[cut].role == "user") f.head.push_back({"assistant", "Understood. I continue from these notes.", "", {}});
    f.head_tokens = std::accumulate(snap.tokens.begin(), snap.tokens.begin() + (ptrdiff_t)cut, size_t{0});
    return f;
}

std::vector<Message> with_head(const Frozen& f, const std::vector<Message>& msgs) {
    std::vector<Message> out = f.head;
    out.insert(out.end(), msgs.begin() + (ptrdiff_t)f.cut, msgs.end());
    return out;
}

size_t head_cost(const Frozen& f, const TokenCounter& count) {
    size_t n = 0;
    for (const auto& m : f.head) n += 6 + count(m.content);
    return n;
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
    const auto chosen = select_entries(snap, msgs, entries, p, budget > ev_tokens ? budget - ev_tokens : 0);
    std::vector<uint64_t> keys;
    for (const size_t i : chosen) keys.push_back(snap.sections[entries[i].section].key);
    const std::string text = context_text(snap.evergreen, entries, chosen, entries.size() - chosen.size());
    r.frozen = build_frozen(snap, msgs, cut, text, keys);
    r.msgs = with_head(r.frozen, msgs);
    r.rewritten = r.fresh = true;
    r.sections_old = entries.size(), r.sections_kept = chosen.size();
    r.digests = (size_t)std::count_if(chosen.begin(), chosen.end(), [&](size_t i) { return entries[i].digest; });
    return true;
}

}  // namespace

Compacted compact(const Snapshot& snap, const std::vector<Message>& msgs, size_t overhead_tokens,
                  const CompactParams& p, const TokenCounter& count) {
    Compacted r;
    r.msgs = msgs;
    const size_t all = std::accumulate(snap.tokens.begin(), snap.tokens.end(), size_t{0});
    r.prompt_tokens = overhead_tokens + all;
    const Frozen& f = snap.frozen;
    const bool frozen = f.valid() && f.cut <= msgs.size();
    if (frozen) {
        r.msgs = with_head(f, msgs);
        r.rewritten = true;
        r.prompt_tokens = overhead_tokens + all - std::min(all, f.head_tokens) + head_cost(f, count);
    }
    if (snap.sections.size() < 2 || (double)r.prompt_tokens <= p.trigger * (double)p.n_ctx) return r;
    const size_t body = body_start(msgs);
    const size_t cut = tail_start(snap, (size_t)(p.tail_frac * (double)p.n_ctx), frozen ? f.cut : body);
    if (cut <= body || cut >= msgs.size() || (frozen && cut <= f.cut)) return r;
    if (!compact_fresh(r, snap, msgs, p, count, cut)) return r;
    const size_t head_all = std::accumulate(snap.tokens.begin(), snap.tokens.begin() + (ptrdiff_t)cut, size_t{0});
    r.prompt_tokens = overhead_tokens + all - head_all + head_cost(r.frozen, count);
    return r;
}

}  // namespace tona::context
