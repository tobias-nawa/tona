// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/compact_passage.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace tona::context {

namespace {

// One passage is a sixteenth of the room it can fill, so that the room holds the best passages of several places of the
// text and not one block (a room of 8,700 tokens gives passages of about 540 tokens, some thirty lines).
constexpr size_t kPassagesPerRoom = 16;
// The bytes per token are read from this many bytes of the text: long enough to hold prose, code and numbers alike
constexpr size_t kSampleBytes = 16384;

struct Passage {
    std::string text;
    double at = 0.0;  // share of the text before this passage
};

size_t content_bytes(const Message* first, size_t n) {
    size_t b = 0;
    for (size_t i = 0; i < n; i++) b += first[i].content.size();
    return b;
}

double bytes_per_token(const Message* first, size_t n, const TokenCounter& count) {
    std::string sample;
    for (size_t i = 0; i < n && sample.size() < kSampleBytes; i++) sample += first[i].content.substr(0, kSampleBytes);
    sample.resize(std::min(sample.size(), kSampleBytes));
    const size_t t = sample.empty() ? 0 : count(sample);
    return t == 0 ? 1.0 : std::max(1.0, static_cast<double>(sample.size()) / static_cast<double>(t));
}

// A cut that keeps UTF-8 sequences whole and prefers a space
size_t safe_cut(const std::string& s, size_t from, size_t want) {
    size_t end = std::min(s.size(), from + want);
    if (end == s.size()) return end;
    size_t back = end;
    while (back > from + 1 && s[back] != ' ' && s[back] != '\n') back--;
    if (back > from + want / 2) return back + 1;
    while (end < s.size() && (static_cast<unsigned char>(s[end]) & 0xC0) == 0x80) end++;
    return end;
}

std::vector<Passage> split_passages(const Message* first, size_t n, size_t target_bytes) {
    std::vector<Passage> out;
    const double total = static_cast<double>(std::max<size_t>(content_bytes(first, n), 1));
    size_t seen = 0;
    Passage cur;
    const auto flush = [&] {
        if (!cur.text.empty()) out.push_back(std::move(cur));
        cur = Passage{};
    };
    for (size_t i = 0; i < n; i++) {
        const std::string& s = first[i].content;
        size_t pos = 0;
        while (pos < s.size()) {
            size_t eol = s.find('\n', pos);
            eol = eol == std::string::npos ? s.size() : eol + 1;
            if (eol - pos > target_bytes) {  // a line longer than a passage
                flush();
                eol = safe_cut(s, pos, target_bytes);
            } else if (cur.text.size() + (eol - pos) > target_bytes) {
                flush();
            }
            if (cur.text.empty()) cur.at = static_cast<double>(seen + pos) / total;
            cur.text.append(s, pos, eol - pos);
            pos = eol;
        }
        seen += s.size();
        if (cur.text.size() >= target_bytes) flush();
    }
    flush();
    return out;
}

}  // namespace

bool exceeds_room(const Message* first, size_t n, size_t cap_tokens, const TokenCounter& count) {
    const size_t bytes = content_bytes(first, n);
    if (bytes <= cap_tokens) return false;
    return static_cast<double>(bytes) / bytes_per_token(first, n, count) > static_cast<double>(cap_tokens);
}

RecallOptions recall_options(const CompactParams& p) {
    RecallOptions o;
    o.words = p.recall_words;
    o.cover_known_only = p.recall_cover_known;
    o.shared_start = p.recall_shared_start;
    o.contained = p.recall_contained;
    o.unknown_weight = p.recall_unknown_weight;
    o.search_fallback = p.recall_search_fallback;
    return o;
}

bool holds_long_user_text(const Message* first, size_t n, size_t cap_tokens, const TokenCounter& count) {
    for (size_t i = 0; i < n; i++) {
        if (first[i].role == "user" && exceeds_room(&first[i], 1, cap_tokens, count)) return true;
    }
    return false;
}

// After the passages the request names, the next best by cover (the answer may stand in another passage with the same
// words) down to `min_cover` of the best
static void add_next_best(std::vector<RecallHit>& order, const std::vector<RecallHit>& by_cover, double min_cover) {
    const size_t named = order.size();
    const double floor = by_cover.empty() ? 0.0 : by_cover.front().cover * min_cover;
    for (const auto& h : by_cover) {
        if (h.cover < floor) break;
        const bool taken = std::any_of(order.begin(), order.begin() + static_cast<ptrdiff_t>(named),
                                       [&](const RecallHit& o) { return o.cand == h.cand; });
        if (!taken) order.push_back(h);
    }
}

std::string recall_passages(const Message* first, size_t n, const PassageAsk& ask, const CompactParams& p,
                            const RecallOptions& options, const TokenCounter& count) {
    const size_t cap_tokens = ask.cap_tokens;
    const std::string& request = ask.request;
    if (cap_tokens == 0) return {};
    const double bpt = bytes_per_token(first, n, count);
    const size_t unit = std::max<size_t>(std::min(ask.share_tokens, cap_tokens) / kPassagesPerRoom, 1);
    const auto passages = split_passages(first, n, static_cast<size_t>(static_cast<double>(unit) * bpt));
    std::vector<std::vector<std::string>> terms;
    terms.reserve(passages.size());
    std::vector<const std::vector<std::string>*> docs;
    docs.reserve(passages.size());
    for (const auto& ps : passages) {
        const std::vector<Message> one = {{"user", ps.text, "", {}}};
        terms.push_back(section_terms(one, 0, 1, p.recall_words));
    }
    for (const auto& t : terms) docs.push_back(&t);
    RecallOptions opts = options;
    opts.search_fallback = false;
    opts.requests = nullptr;
    // First what each named thing adds, then the next best by cover (the answer may stand in another passage with the
    // same words), as far as the room goes
    auto order = recall_steps(docs, request, 2, p.recall_cover, opts);
    if (order.empty()) return {};
    const size_t named = order.size();
    add_next_best(order, recall_hits(docs, request, p.recall_cover, 2, opts), p.recall_cover);
    // The heading and the position line of each passage are part of what the room pays for
    const std::string heading =
        "### Earlier section (a longer text: only the passages that match the request follow; the rest of the text "
        "exists and is not shown)\n";
    const auto shown = [&](size_t c) {
        char head[64];
        snprintf(head, sizeof head, "[passage at %d%% of the text]\n",
                 static_cast<int>(std::lround(passages[c].at * 100.0)));
        std::string t = head + passages[c].text;
        if (t.back() != '\n') t += '\n';
        return t;
    };
    // What the request names may use the free room; the next best passages stay within the section's share
    const size_t share = std::min(ask.share_tokens, cap_tokens);
    const auto room_of = [&](size_t i) { return i < named ? cap_tokens : share; };
    std::vector<size_t> chosen;
    size_t used = count(heading);
    for (size_t i = 0; i < order.size() && used + unit <= room_of(i); i++) {  // less room left than one passage: stop
        const size_t t = count(shown(order[i].cand));
        if (used + t > room_of(i)) continue;
        used += t;
        chosen.push_back(order[i].cand);
    }
    if (chosen.empty()) return {};
    std::sort(chosen.begin(), chosen.end());
    std::string out = heading;
    for (const size_t c : chosen) out += shown(c);
    return out;
}

void add_spread_hits(std::vector<RecallHit>& hits, const std::vector<const std::vector<std::string>*>& docs,
                     const std::vector<bool>& is_long, const std::string& request, const CompactParams& p,
                     const RecallOptions& options) {
    std::vector<const std::vector<std::string>*> longs;
    std::vector<size_t> at;
    for (size_t i = 0; i < docs.size(); i++) {
        if (!is_long[i]) continue;
        longs.push_back(docs[i]);
        at.push_back(i);
    }
    if (longs.size() < 2) return;
    RecallOptions opts = options;
    opts.search_fallback = false;
    const auto picks = recall_steps(longs, request, 2, p.recall_cover, opts);
    double held = 0.0;
    for (const auto& h : picks) held += h.cover;
    if (held < p.recall_cover) return;
    for (const auto& h : picks) {
        const auto same = [&](const RecallHit& o) { return o.cand == at[h.cand]; };
        if (std::none_of(hits.begin(), hits.end(), same)) hits.push_back({at[h.cand], h.cover, h.matched});
    }
}

}  // namespace tona::context
