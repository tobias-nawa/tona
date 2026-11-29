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
    return stop.count(w) > 0;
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
        const auto it = df.find(w);
        if (stop_word(w) || it == df.end() || !seen.insert(w).second) continue;
        q.emplace_back(w, std::log(1 + ((double)docs.size() - it->second + 0.5) / (it->second + 0.5)));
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
        r.score = w.relevance * r.relevance + w.age * r.age + w.trending * r.trending +
                  (cands[i].was_selected ? w.sticky : 0);
        out.push_back(r);
    }
    std::stable_sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
    return out;
}

}  // namespace tona::context
