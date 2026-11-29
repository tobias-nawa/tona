// Ranking of section summaries at compaction time, like hits of a search: score = relevance + age + trending, each
// scaled to [0,1]. Weights are settings; the tuned values are in research/79-engine-compaction.md.
#pragma once

#include <string>
#include <vector>

#include "context/section.h"

namespace tona::context {

struct RankWeights {
    double relevance = 0.5, age = 0.2, trending = 0.3;
    double age_half_life = 8;    // sections after which the age score halves
    double event_half_life = 6;  // sections after which a demand event counts half
    double sticky = 0.05;        // bonus for a section the last compaction kept (keeps the head stable)
};

struct Candidate {
    size_t section = 0;              // index into the section list
    std::string summary;             // text the relevance is computed on
    std::vector<std::string> items;  // anchors of the section: what a later turn can ask for again
    bool was_selected = false;
};

struct RankedSection {
    size_t section = 0;
    double score = 0, relevance = 0, age = 0, trending = 0;
};

// BM25 of each document against the query, scaled to [0,1] (all zero if no term matches)
std::vector<double> bm25(const std::vector<std::string>& docs, const std::string& query);

// Demand events per candidate: assistant messages after the section that name one of its items (a path in a tool
// call, a symbol or error string in the text), weighted by 0.5^(sections since the event / event_half_life). Only
// assistant messages count: a harness that re-injects a file after a compaction writes user or tool messages.
std::vector<double> demand_events(const std::vector<Message>& msgs, const std::vector<Section>& sections,
                                  const std::vector<Candidate>& cands, double event_half_life);

// A section whose original text covers the current request: cover = share of the idf mass of the request's terms
// (terms in at least one candidate, stop words dropped) that the section contains
struct RecallHit {
    size_t cand = 0;
    double cover = 0, mass = 0;  // mass: idf mass matched (ties between equal covers)
    size_t matched = 0;
};
// Candidates given as sorted distinct term lists; hits with at least min_matched terms and min_cover, best first
std::vector<RecallHit> recall_hits(const std::vector<const std::vector<std::string>*>& docs, const std::string& query,
                                   double min_cover, size_t min_matched);

// Scores, best first
std::vector<RankedSection> rank_sections(const std::vector<Message>& msgs, const std::vector<Section>& sections,
                                         const std::vector<Candidate>& cands, const std::string& query,
                                         const RankWeights& w);

}  // namespace tona::context
