// Ranking of section summaries at compaction time, like hits of a search: score = relevance + age + trending, each
// scaled to [0,1]. Weights are settings; the tuned values are in research/79-engine-compaction.md.
#pragma once

#include <string>
#include <vector>

#include "context/features.h"
#include "context/section.h"

namespace tona::context {

struct RankWeights {
    double relevance = 0.30, age = 0.10, trending = 0.20;
    // Features beyond the first three; stale and refetch subtract. 0 switches one off (the ablation).
    double importance = 0.25, stale = 0.30, refetch = 0.10, open = 0.15, rating = 0;
    double mmr = 0.5;            // redundancy penalty in the selection: 0 off
    double supersede = 0;        // term overlap from which a newer chosen section replaces an older one: 0 off
    bool knapsack = true;        // fill the budget by score per token; false: by score
    double age_half_life = 8;    // sections after which the age score halves
    double event_half_life = 6;  // sections after which a demand event counts half
    double sticky = 0.05;        // bonus for a section the last compaction kept (keeps the head stable)
};

struct Candidate {
    size_t section = 0;              // index into the section list
    std::string summary;             // text the relevance is computed on
    std::vector<std::string> items;  // anchors of the section: what a later turn can ask for again
    bool was_selected = false;
    SectionFeatures f;
    double rating = 0;  // 0..1 from the summarizer's 1-5 rating, 0 if none
    size_t tokens = 0;  // what the section costs in the head
};

struct RankedSection {
    size_t section = 0;
    double score = 0, relevance = 0, age = 0, trending = 0;
    SectionFeatures f;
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

// Fills the budget in the order of the ranking: by score per token (knapsack) with a redundancy penalty, the score of
// a candidate shrinks by mmr * (largest term overlap with a chosen one). Returns indices into cands, chosen order.
std::vector<size_t> select_by_value(const std::vector<RankedSection>& ranked, const std::vector<Candidate>& cands,
                                    size_t budget, const RankWeights& w);

// Scores, best first
std::vector<RankedSection> rank_sections(const std::vector<Message>& msgs, const std::vector<Section>& sections,
                                         const std::vector<Candidate>& cands, const std::string& query,
                                         const RankWeights& w);

}  // namespace tona::context
