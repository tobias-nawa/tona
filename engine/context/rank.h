// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Section ranking (BM25, recency, demand events, staleness, refetchability), value-per-token MMR selection, and
// IDF-weighted topic recall for Lookback v2 (#74).
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "context/features.h"

namespace tona::context {

struct RankWeights {
    double relevance = 0.25;
    double age = 0.15;
    double trending = 0.20;
    double importance = 0.25;
    double stale = 0.55;  // strong penalty for sections whose items were superseded
    double refetch = 0.10;
    double open = 0.10;
    double sticky = 0.05;
    double mmr = 0.45;
    double age_half_life = 8.0;
    double event_half_life = 6.0;
    bool knapsack = true;
};

struct Candidate {
    size_t section = 0;
    std::string summary;
    size_t tokens = 0;
    std::vector<std::string> items;
    SectionFeatures f;
    bool was_selected = false;
};

struct RankedSection {
    size_t section = 0;
    double score = 0.0;
    double relevance = 0.0;
    double age = 0.0;
    double trending = 0.0;
    SectionFeatures f;
};

struct RecallOptions {
    TermOptions words;
    // The share of the request that has to be found counts only words that occur in at least one archived section: a
    // word that is in none of them (filler, another language, a paraphrase) cannot name a section
    bool cover_known_only = false;
    // Share of its IDF mass that a query word counts when no section has it (1: as before, 0: like cover_known_only)
    double unknown_weight = 1.0;
    // Other words for a query word (a synonym, the same word in the other language), keyed by the processed query
    // term. A query word that is missing from a section but has an alternative there counts with `alt_weight`.
    std::unordered_map<std::string, std::vector<std::string>> alternatives;
    double alt_weight = 0.6;
    // Word forms without a language: two words match when they start alike (retry, retries; Rechnung, Rechnungen) or
    // when one sits inside the other (merged, gemerged; export, Rechnungsexport)
    bool shared_start = false;
    bool contained = false;
    // Term sets of the earlier user requests of the session. A query word that most of them contain (the wording a
    // tool-driven session repeats) counts by one minus its share of the requests; fewer than `min_requests` of them
    // switch this off.
    const std::vector<std::vector<std::string>>* requests = nullptr;
    size_t min_requests = 4;
    // Search-only words of a section (kSearchMark) count only in a second pass, run when the first pass over the words
    // of the sections finds nothing: a request that the plain ranking answers cannot change.
    bool search_fallback = false;
    bool search_terms = true;  // the pass counts search-only words (set by the fallback for its first pass)
};

struct RecallHit {
    size_t cand = 0;
    double cover = 0.0;
    size_t matched = 0;
};

std::vector<double> bm25(const std::vector<std::string>& docs, const std::string& query);
std::vector<RankedSection> rank_sections(const std::vector<Message>& msgs, const std::vector<Section>& sections,
                                         const std::vector<Candidate>& cands, const std::string& query,
                                         const RankWeights& w);
std::vector<size_t> select_by_value(const std::vector<RankedSection>& ranked, const std::vector<Candidate>& cands,
                                    size_t budget, const RankWeights& w);
std::vector<RecallHit> recall_hits(const std::vector<const std::vector<std::string>*>& docs, const std::string& query,
                                   double min_cover, size_t min_terms, const RecallOptions& opts = {});

// Passage choice inside a section that passed recall_hits: the passage with the most weight of request words that no
// earlier pick holds, then the next one by what it adds, until a pick adds less than `floor_share` of the mean weight
// of one request word. A request that names one thing gets one passage, one that names twenty things gets one for each.
// The first pick needs `min_terms` request words. `cover` of a hit is the share of the request weight the pick added.
std::vector<RecallHit> recall_steps(const std::vector<const std::vector<std::string>*>& docs, const std::string& query,
                                    size_t min_terms, double floor_share, const RecallOptions& opts = {});

}  // namespace tona::context
