#include "context/rank.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace tona::context {

namespace {

void scale01(std::vector<double>& v) {
    if (v.empty()) return;
    const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
    const double a = *lo, b = *hi;
    for (double& x : v) x = b > a ? (x - a) / (b - a) : 0;
}

std::string assistant_text(const Message& m) {
    std::string s = m.content;
    for (const auto& c : m.calls) s += "\n" + c.name + " " + c.args.dump();
    return s;
}

}  // namespace

std::vector<double> bm25(const std::vector<std::string>& docs, const std::string& query) {
    constexpr double k1 = 1.2, b = 0.75;
    std::vector<std::unordered_map<std::string, int>> tf(docs.size());
    std::vector<double> len(docs.size());
    std::unordered_map<std::string, int> df;
    double avg = 0;
    for (size_t i = 0; i < docs.size(); i++) {
        const auto t = terms(docs[i]);
        len[i] = (double)t.size(), avg += len[i];
        for (const auto& w : t) tf[i][w]++;
        for (const auto& kv : tf[i]) df[kv.first]++;
    }
    avg = docs.empty() ? 1 : std::max(1.0, avg / (double)docs.size());
    std::unordered_set<std::string> q;
    for (auto& w : terms(query)) q.insert(std::move(w));
    std::vector<double> score(docs.size(), 0);
    for (const auto& w : q) {
        const auto d = df.find(w);
        if (d == df.end()) continue;
        const double idf = std::log(1 + ((double)docs.size() - d->second + 0.5) / (d->second + 0.5));
        for (size_t i = 0; i < docs.size(); i++) {
            const auto it = tf[i].find(w);
            if (it == tf[i].end()) continue;
            const double f = it->second;
            score[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len[i] / avg));
        }
    }
    scale01(score);
    return score;
}

namespace {

bool stop_word(const std::string& w) {
    static const std::unordered_set<std::string> stop = {
        "the", "and", "to", "which", "it",     "is",   "of",  "in",  "for", "that", "this", "back", "what",
        "how", "did", "we", "you",   "please", "with", "was", "are", "can", "our",  "from", "use"};
    return stop.contains(w);
}

}  // namespace

std::vector<RecallHit> recall_hits(const std::vector<const std::vector<std::string>*>& docs, const std::string& query,
                                   double min_cover, size_t min_matched) {
    std::unordered_map<std::string, int> df;
    for (const auto* d : docs)
        for (const auto& w : *d) df[w]++;
    std::vector<std::pair<std::string, double>> q;  // term, idf
    std::unordered_set<std::string> seen;
    for (auto& w : terms(query)) {
        if (stop_word(w) || !seen.insert(w).second) continue;
        // A term no section has still counts (df 0, the largest weight): a request that is mostly new words must not
        // be covered by the few common words it shares with a section
        const auto it = df.find(w);
        const int d = it == df.end() ? 0 : it->second;
        q.emplace_back(w, std::log(1 + ((double)docs.size() - d + 0.5) / (d + 0.5)));
    }
    double all = 0;
    for (const auto& t : q) all += t.second;
    std::vector<RecallHit> out;
    for (size_t i = 0; i < docs.size() && all > 0; i++) {
        RecallHit h;
        h.cand = i;
        for (const auto& t : q)
            if (std::binary_search(docs[i]->begin(), docs[i]->end(), t.first)) h.mass += t.second, h.matched++;
        h.cover = h.mass / all;
        if (h.matched >= min_matched && h.cover >= min_cover) out.push_back(h);
    }
    std::stable_sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return a.cover != b.cover ? a.cover > b.cover : a.mass > b.mass;
    });
    return out;
}

std::vector<double> demand_events(const std::vector<Message>& msgs, const std::vector<Section>& sections,
                                  const std::vector<Candidate>& cands, double event_half_life) {
    // item -> (section of the assistant message that names it), one entry per message
    std::unordered_map<std::string, std::vector<size_t>> named;
    for (size_t s = 0; s < sections.size(); s++)
        for (size_t i = sections[s].first; i < sections[s].last && i < msgs.size(); i++) {
            if (msgs[i].role != "assistant") continue;
            for (auto& a : anchors(assistant_text(msgs[i]), 80)) named[a].push_back(s);
        }
    std::vector<double> out(cands.size(), 0);
    const size_t newest = sections.empty() ? 0 : sections.size() - 1;
    for (size_t c = 0; c < cands.size(); c++)
        for (const auto& item : cands[c].items) {
            const auto it = named.find(item);
            if (it == named.end()) continue;
            for (const size_t s : it->second)
                if (s > cands[c].section)
                    out[c] += std::pow(0.5, (double)(newest - s) / std::max(0.1, event_half_life));
        }
    return out;
}

std::vector<RankedSection> rank_sections(const std::vector<Message>& msgs, const std::vector<Section>& sections,
                                         const std::vector<Candidate>& cands, const std::string& query,
                                         const RankWeights& w) {
    std::vector<std::string> docs;
    docs.reserve(cands.size());
    for (const auto& c : cands) docs.push_back(c.summary);
    const std::vector<double> rel = bm25(docs, query);
    std::vector<double> trend = demand_events(msgs, sections, cands, w.event_half_life);
    for (double& t : trend) t = std::log1p(t);
    scale01(trend);
    std::vector<RankedSection> out;
    const size_t newest = sections.empty() ? 0 : sections.size() - 1;
    for (size_t i = 0; i < cands.size(); i++) {
        RankedSection r;
        r.section = cands[i].section;
        r.relevance = rel[i], r.trending = trend[i];
        r.age = std::pow(0.5, (double)(newest - cands[i].section) / std::max(0.1, w.age_half_life));
        r.f = cands[i].f;
        r.score = w.relevance * r.relevance + w.age * r.age + w.trending * r.trending + w.importance * r.f.importance -
                  w.stale * r.f.stale - w.refetch * r.f.refetch + w.open * r.f.open + w.rating * cands[i].rating +
                  (cands[i].was_selected ? w.sticky : 0);
        out.push_back(r);
    }
    std::stable_sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
    return out;
}

namespace {

double overlap(const std::vector<std::string>& a, const std::vector<std::string>& b) {
    size_t i = 0, j = 0, both = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j])
            both++, i++, j++;
        else if (a[i] < b[j])
            i++;
        else
            j++;
    }
    const size_t uni = a.size() + b.size() - both;
    return uni ? (double)both / (double)uni : 0;
}

std::vector<std::string> term_set(const std::string& text) {
    std::vector<std::string> t = terms(text);
    std::sort(t.begin(), t.end());
    t.erase(std::unique(t.begin(), t.end()), t.end());
    return t;
}

// A chosen section replaces the older ones that say nearly the same: the newer value of a fact wins over the old one.
// Removes them from the candidates left and from the chosen set; returns the tokens given back.
size_t retire_older(size_t newer, double threshold, const std::vector<Candidate>& cands,
                    const std::vector<std::vector<std::string>>& sets, std::vector<size_t>& left,
                    std::vector<size_t>& chosen) {
    size_t given_back = 0;
    const auto older = [&](size_t c) {
        return cands[c].section < cands[newer].section && overlap(sets[c], sets[newer]) >= threshold;
    };
    std::erase_if(left, older);
    for (const size_t c : chosen)
        if (older(c)) given_back += cands[c].tokens;
    std::erase_if(chosen, older);
    return given_back;
}

}  // namespace

std::vector<size_t> select_by_value(const std::vector<RankedSection>& ranked, const std::vector<Candidate>& cands,
                                    size_t budget, const RankWeights& w) {
    std::unordered_map<size_t, size_t> by_section;  // section index -> candidate index
    for (size_t i = 0; i < cands.size(); i++) by_section[cands[i].section] = i;
    std::vector<std::vector<std::string>> sets(cands.size());
    for (size_t i = 0; i < cands.size(); i++) sets[i] = term_set(cands[i].summary);
    std::vector<size_t> left, chosen;
    for (const auto& r : ranked) left.push_back(by_section[r.section]);
    std::unordered_map<size_t, double> score;
    for (const auto& r : ranked) score[by_section[r.section]] = r.score;
    size_t used = 0;
    while (!left.empty()) {
        size_t best = left.size();
        double best_value = -1e300;
        for (size_t k = 0; k < left.size(); k++) {
            const size_t c = left[k];
            if (used + cands[c].tokens > budget || score[c] <= 0) continue;
            double sim = 0;
            for (const size_t j : chosen) sim = std::max(sim, overlap(sets[c], sets[j]));
            const double s = score[c] - w.mmr * sim * score[c];
            if (s <= 0) continue;
            const double value = w.knapsack ? s / (double)std::max<size_t>(cands[c].tokens, 1) : s;
            if (value > best_value) best = k, best_value = value;
        }
        if (best == left.size()) break;
        const size_t picked = left[best];
        used += cands[picked].tokens;
        chosen.push_back(picked);
        left.erase(left.begin() + (ptrdiff_t)best);
        if (w.supersede > 0) used -= std::min(used, retire_older(picked, w.supersede, cands, sets, left, chosen));
    }
    return chosen;
}

}  // namespace tona::context
