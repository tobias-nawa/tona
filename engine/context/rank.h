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

// Scores, best first
std::vector<RankedSection> rank_sections(const std::vector<Message>& msgs, const std::vector<Section>& sections,
                                         const std::vector<Candidate>& cands, const std::string& query,
                                         const RankWeights& w);

}  // namespace tona::context
