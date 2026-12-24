// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/rank.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include "context/text.h"

namespace tona::context {

namespace {

void scale01(std::vector<double>& v) {
    double hi = 0.0;
    for (const double x : v) hi = std::max(hi, x);
    if (hi <= 0.0) return;
    for (double& x : v) x /= hi;
}

std::string assistant_text(const Message& m) {
    std::string out = m.content;
    for (const auto& c : m.calls) out += " " + c.args.dump();
    return out;
}

std::vector<double> demand_events(const std::vector<Message>& msgs, const std::vector<Section>& sections,
                                  const std::vector<Candidate>& cands, double half_life) {
    std::unordered_map<std::string, std::vector<size_t>> named;
    for (size_t s = 0; s < sections.size(); s++) {
        for (size_t i = sections[s].first; i < sections[s].last && i < msgs.size(); i++) {
            if (msgs[i].role != "assistant") continue;
            for (auto& a : anchors(assistant_text(msgs[i]), 60)) named[a].push_back(s);
        }
    }
    std::vector<double> out(cands.size(), 0.0);
    const size_t newest = sections.empty() ? 0 : sections.size() - 1;
    for (size_t c = 0; c < cands.size(); c++) {
        for (const auto& item : cands[c].items) {
            const auto it = named.find(item);
            if (it == named.end()) continue;
            for (const size_t s : it->second) {
                if (s > cands[c].section) {
                    out[c] += std::pow(0.5, static_cast<double>(newest - s) / std::max(0.1, half_life));
                }
            }
        }
    }
    return out;
}

std::vector<std::string> term_set(std::string_view text, const TermOptions& opts = {}) {
    std::vector<std::string> t = terms(text, opts);
    std::sort(t.begin(), t.end());
    t.erase(std::unique(t.begin(), t.end()), t.end());
    return t;
}

double jaccard(const std::vector<std::string>& a, const std::vector<std::string>& b) {
    size_t i = 0;
    size_t j = 0;
    size_t both = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            both++;
            i++;
            j++;
        } else if (a[i] < b[j]) {
            i++;
        } else {
            j++;
        }
    }
    const size_t uni = a.size() + b.size() - both;
    return uni > 0 ? static_cast<double>(both) / static_cast<double>(uni) : 0.0;
}

struct PickPool {
    const std::vector<Candidate>& cands;
    const std::vector<std::vector<std::string>>& sets;
    const std::unordered_map<size_t, double>& score;
    const RankWeights& w;
};

size_t pick_best(const std::vector<size_t>& left, const std::vector<size_t>& chosen, size_t room,
                 const PickPool& pool) {
    size_t best = left.size();
    double best_val = -1e300;
    for (size_t k = 0; k < left.size(); k++) {
        const size_t c = left[k];
        const double base = pool.score.at(c);
        if (pool.cands[c].tokens > room || base <= 0.0) continue;
        double sim = 0.0;
        for (const size_t j : chosen) sim = std::max(sim, jaccard(pool.sets[c], pool.sets[j]));
        const double s = base - pool.w.mmr * sim * base;
        if (s <= 0.0) continue;
        const double val = pool.w.knapsack ? s / static_cast<double>(std::max<size_t>(pool.cands[c].tokens, 1)) : s;
        if (val > best_val) {
            best = k;
            best_val = val;
        }
    }
    return best;
}

}  // namespace

std::vector<double> bm25(const std::vector<std::string>& docs, const std::string& query) {
    std::vector<double> scores(docs.size(), 0.0);
    if (docs.empty()) return scores;
    const auto qterms = term_set(query);
    if (qterms.empty()) return scores;

    std::vector<std::unordered_map<std::string, size_t>> tf(docs.size());
    std::unordered_map<std::string, size_t> df;
    double avg_len = 0.0;
    for (size_t i = 0; i < docs.size(); i++) {
        const auto toks = terms(docs[i]);
        avg_len += static_cast<double>(toks.size());
        for (const auto& t : toks) tf[i][t]++;
        for (const auto& [t, _] : tf[i]) df[t]++;
    }
    avg_len = std::max(1.0, avg_len / static_cast<double>(docs.size()));

    constexpr double kK1 = 1.5;
    constexpr double kB = 0.75;
    const double n_docs = static_cast<double>(docs.size());
    for (size_t i = 0; i < docs.size(); i++) {
        double dl = 0.0;
        for (const auto& [_, c] : tf[i]) dl += static_cast<double>(c);
        for (const auto& qt : qterms) {
            const auto it = tf[i].find(qt);
            if (it == tf[i].end()) continue;
            const double f = static_cast<double>(it->second);
            const double idf =
                std::log((n_docs - static_cast<double>(df[qt]) + 0.5) / (static_cast<double>(df[qt]) + 0.5) + 1.0);
            scores[i] += idf * (f * (kK1 + 1.0)) / (f + kK1 * (1.0 - kB + kB * dl / avg_len));
        }
    }
    scale01(scores);
    return scores;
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
    out.reserve(cands.size());
    const size_t newest = sections.empty() ? 0 : sections.size() - 1;
    for (size_t i = 0; i < cands.size(); i++) {
        RankedSection r;
        r.section = cands[i].section;
        r.relevance = rel[i];
        r.trending = trend[i];
        r.age = std::pow(0.5, static_cast<double>(newest - cands[i].section) / std::max(0.1, w.age_half_life));
        r.f = cands[i].f;
        r.score = w.relevance * r.relevance + w.age * r.age + w.trending * r.trending + w.importance * r.f.importance -
                  w.stale * r.f.stale - w.refetch * r.f.refetch + w.open * r.f.open +
                  (cands[i].was_selected ? w.sticky : 0.0);
        out.push_back(r);
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const RankedSection& a, const RankedSection& b) { return a.score > b.score; });
    return out;
}

std::vector<size_t> select_by_value(const std::vector<RankedSection>& ranked, const std::vector<Candidate>& cands,
                                    size_t budget, const RankWeights& w) {
    std::unordered_map<size_t, size_t> by_section;
    for (size_t i = 0; i < cands.size(); i++) by_section[cands[i].section] = i;
    std::vector<std::vector<std::string>> sets(cands.size());
    for (size_t i = 0; i < cands.size(); i++) sets[i] = term_set(cands[i].summary);

    std::vector<size_t> left;
    std::vector<size_t> chosen;
    std::unordered_map<size_t, double> score;
    for (const auto& r : ranked) {
        const size_t idx = by_section[r.section];
        left.push_back(idx);
        score[idx] = r.score;
    }

    size_t used = 0;
    const PickPool pool{cands, sets, score, w};
    while (!left.empty()) {
        const size_t best = pick_best(left, chosen, budget - std::min(used, budget), pool);
        if (best == left.size()) break;
        const size_t picked = left[best];
        used += cands[picked].tokens;
        chosen.push_back(picked);
        left.erase(left.begin() + static_cast<ptrdiff_t>(best));
    }
    return chosen;
}

namespace {

// IDF mass per query word over the archived sections, and the mass the share found is measured against
struct QueryMass {
    std::unordered_map<std::string, double> idf;
    double total = 0.0;
};

// Words of at least four characters match when they share at least three quarters of the shorter one at the start
// (and not fewer than four characters)
bool starts_alike(const std::string& t, const std::string& d) {
    const size_t shorter = std::min(code_points(t), code_points(d));
    if (shorter < 4) return false;
    return common_start(t, d) >= std::max<size_t>(4, (shorter * 3 + 3) / 4);
}

// Bytes of the first `n` code points of a UTF-8 word
size_t start_bytes(const std::string& w, size_t n) {
    size_t i = 0;
    for (size_t k = 0; k < n && i < w.size(); k++) {
        const unsigned char b = static_cast<unsigned char>(w[i]);
        i += b >= 0xF0U ? 4 : b >= 0xE0U ? 3 : b >= 0xC0U ? 2 : 1;
    }
    return std::min(i, w.size());
}

bool has_similar_word(const std::vector<std::string>& doc, const std::string& t, const RecallOptions& opts) {
    if (opts.shared_start && code_points(t) >= 4) {
        const std::string head = t.substr(0, start_bytes(t, 4));
        for (auto it = std::lower_bound(doc.begin(), doc.end(), head); it != doc.end() && it->starts_with(head); ++it) {
            if (starts_alike(t, *it)) return true;
        }
    }
    if (!opts.contained) return false;
    for (const auto& d : doc) {
        if (!d.empty() && d[0] == kSearchMark) continue;
        const std::string& shorter = d.size() < t.size() ? d : t;
        const std::string& longer = d.size() < t.size() ? t : d;
        if (code_points(shorter) >= 5 && shorter.size() < longer.size() && longer.contains(shorter)) {
            return true;
        }
    }
    return false;
}

// 1 for a query word that the section holds (or a similar one), `alt_weight` when only one of its alternatives is
// there, else 0
double word_weight(const std::vector<std::string>& doc, const std::string& t, const RecallOptions& opts) {
    if (std::binary_search(doc.begin(), doc.end(), t)) return 1.0;
    if (opts.search_terms && std::binary_search(doc.begin(), doc.end(), kSearchMark + t))
        return 1.0;  // exact match only
    if ((opts.shared_start || opts.contained) && has_similar_word(doc, t, opts)) return 1.0;
    const auto it = opts.alternatives.find(t);
    if (it == opts.alternatives.end()) return 0.0;
    for (const auto& a : it->second) {
        if (std::binary_search(doc.begin(), doc.end(), a)) return opts.alt_weight;
    }
    return 0.0;
}

// The share of the earlier requests that contain the word (0 without enough requests)
double request_share(const RecallOptions& opts, const std::string& t) {
    if (!opts.requests || opts.requests->size() < opts.min_requests) return 0.0;
    size_t n = 0;
    for (const auto& r : *opts.requests) n += std::binary_search(r.begin(), r.end(), t) ? 1 : 0;
    return static_cast<double>(n) / static_cast<double>(opts.requests->size());
}

// The sections that hold a query word (or a similar one) decide its IDF. A word that no section has (filler, another
// language, a paraphrase) counts `unknown_weight` of the mass it would get, so that filler of any language costs
// little while the words that name a section still carry the share.
QueryMass query_mass(const std::vector<const std::vector<std::string>*>& docs, const std::vector<std::string>& q,
                     const RecallOptions& opts) {
    QueryMass m;
    const double n_docs = static_cast<double>(docs.size());
    const double unknown = opts.cover_known_only ? 0.0 : opts.unknown_weight;
    for (const auto& t : q) {
        size_t df = 0;
        for (const auto* d : docs) {
            if (d && word_weight(*d, t, opts) > 0.0) df++;
        }
        const double idf = std::log((n_docs + 1.0) / (static_cast<double>(df) + 1.0)) + 1.0;
        m.idf[t] = (df > 0 ? idf : idf * unknown) * (1.0 - request_share(opts, t));
        m.total += m.idf[t];
    }
    return m;
}

// What the top-up below needs besides the passages: the query mass of the picks and the words a passage must hold
struct ExactAsk {
    double total;
    size_t min_terms;
};

// The query words that a passage holds as they are, not as a similar word
size_t exact_matches(const std::vector<std::string>& doc, const std::vector<std::string>& q) {
    return static_cast<size_t>(std::count_if(
        q.begin(), q.end(), [&](const auto& t) { return std::binary_search(doc.begin(), doc.end(), t); }));
}

// A word of the request that stands in few passages (by the words themselves, not by similar ones: quartz, quarter) and
// that no pick holds yet gets the first passage that holds it with `min_terms` request words, when the word weighs at
// least the mean of the request's words. A name that the similar words made common is not lost; filler words of the
// question (answer) stay out because their passage holds nothing else of the request.
void add_exact_holders(const std::vector<const std::vector<std::string>*>& docs, const std::vector<std::string>& q,
                       const RecallOptions& opts, std::vector<bool>& used, std::vector<RecallHit>& picks,
                       const ExactAsk& ask) {
    const double n = static_cast<double>(docs.size());
    const auto holds = [&](size_t i, const std::string& t) {
        return docs[i] && std::binary_search(docs[i]->begin(), docs[i]->end(), t);
    };
    std::vector<double> mass(q.size(), 0.0);
    double sum = 0.0;
    for (size_t j = 0; j < q.size(); j++) {
        size_t df = 0;
        for (size_t i = 0; i < docs.size(); i++) df += holds(i, q[j]) ? 1 : 0;
        if (df == 0) continue;
        mass[j] = (std::log((n + 1.0) / (static_cast<double>(df) + 1.0)) + 1.0) * (1.0 - request_share(opts, q[j]));
        sum += mass[j];
    }
    const double mean = sum / static_cast<double>(q.size());
    for (size_t j = 0; j < q.size(); j++) {
        if (mass[j] <= 0.0 || mass[j] < mean) continue;
        if (std::any_of(picks.begin(), picks.end(), [&](const RecallHit& h) { return holds(h.cand, q[j]); })) continue;
        for (size_t i = 0; i < docs.size(); i++) {
            if (used[i] || !holds(i, q[j]) || exact_matches(*docs[i], q) < ask.min_terms) continue;
            used[i] = true;
            picks.push_back({i, mass[j] / ask.total, 1});
            break;
        }
    }
}

}  // namespace

std::vector<RecallHit> recall_hits(const std::vector<const std::vector<std::string>*>& docs, const std::string& query,
                                   double min_cover, size_t min_terms, const RecallOptions& opts) {
    if (opts.search_fallback) {
        RecallOptions plain = opts;
        plain.search_fallback = false, plain.search_terms = false;
        auto hits = recall_hits(docs, query, min_cover, min_terms, plain);
        if (!hits.empty()) return hits;
    }
    const auto q = term_set(query, opts.words);
    if (docs.empty() || q.size() < min_terms) return {};
    const QueryMass m = query_mass(docs, q, opts);
    if (m.total <= 0.0) return {};

    std::vector<RecallHit> hits;
    for (size_t i = 0; i < docs.size(); i++) {
        if (!docs[i]) continue;
        double mass = 0.0;
        size_t matched = 0;
        for (const auto& t : q) {
            const double w = word_weight(*docs[i], t, opts);
            if (w > 0.0) {
                mass += w * m.idf.at(t);
                matched++;
            }
        }
        const double cover = mass / m.total;
        if (matched >= min_terms && cover >= min_cover) hits.push_back({i, cover, matched});
    }
    std::stable_sort(hits.begin(), hits.end(),
                     [](const RecallHit& a, const RecallHit& b) { return a.cover > b.cover; });
    return hits;
}

namespace {

struct Step {
    size_t doc = 0;
    double add = 0.0;
    size_t matched = 0;
};

// The passage that adds the most request weight to what the picks hold; `doc` is the count of passages when none does
Step best_step(const std::vector<std::vector<double>>& mass, const std::vector<double>& held,
               const std::vector<bool>& used) {
    Step best;
    best.doc = mass.size();
    for (size_t i = 0; i < mass.size(); i++) {
        if (used[i]) continue;
        double add = 0.0;
        size_t matched = 0;
        for (size_t j = 0; j < held.size(); j++) {
            add += std::max(0.0, mass[i][j] - held[j]);
            matched += mass[i][j] > 0.0 ? 1 : 0;
        }
        if (add > best.add) best = {i, add, matched};
    }
    return best;
}

}  // namespace

std::vector<RecallHit> recall_steps(const std::vector<const std::vector<std::string>*>& docs, const std::string& query,
                                    size_t min_terms, double floor_share, const RecallOptions& opts) {
    const auto q = term_set(query, opts.words);
    if (docs.empty() || q.size() < min_terms) return {};
    const QueryMass m = query_mass(docs, q, opts);
    if (m.total <= 0.0) return {};
    std::vector<std::vector<double>> mass(docs.size(), std::vector<double>(q.size(), 0.0));
    for (size_t i = 0; i < docs.size(); i++) {
        if (!docs[i]) continue;
        for (size_t j = 0; j < q.size(); j++) mass[i][j] = word_weight(*docs[i], q[j], opts) * m.idf.at(q[j]);
    }
    const double floor = m.total / static_cast<double>(q.size()) * floor_share;
    std::vector<double> held(q.size(), 0.0);
    std::vector<bool> used(docs.size(), false);
    std::vector<RecallHit> picks;
    for (;;) {
        const Step s = best_step(mass, held, used);
        if (s.doc == docs.size() || (picks.empty() ? s.matched < min_terms : s.add < floor)) break;
        used[s.doc] = true;
        for (size_t j = 0; j < q.size(); j++) held[j] = std::max(held[j], mass[s.doc][j]);
        picks.push_back({s.doc, s.add / m.total, s.matched});
    }
    if (!picks.empty()) add_exact_holders(docs, q, opts, used, picks, {m.total, min_terms});
    return picks;
}

}  // namespace tona::context
