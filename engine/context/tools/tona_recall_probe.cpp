// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Offline recall probe for Lookback (#1637): which archived sections does the word search bring back for a request?
// Usage: tona-recall-probe CASES.json OUT.json [--cover X] [--min-terms N] [--sections N] [--tail N] [--ctx N]
//   [--split-identifiers 0|1] [--stem 0|1] [--german 0|1] [--cover-known 0|1]  (options, each off by default)
//   CASES.json: {"messages": [...], "queries": [{"id": "...", "text": "..."}]}, messages as tona-compact-replay reads
//   them. Sections are cut as the engine cuts them; the last --tail sections stay out as the verbatim tail, all earlier
//   closed sections are archived and searched with recall_hits on the engine's term sets.
//   OUT.json: per query the sections that update_recall would take (up to --sections, within the recall budget of
//   recall_frac * --ctx) with first/last message, cover, matched terms and tokens added, plus the ranked top 30 and the
//   list of archived sections (section_list).
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>

#include "context/compactor.h"
#include "context/tools/compact_replay/replay_io.h"

namespace {

using namespace tona;
using context::json;

struct Opts {
    double cover = 0.50;
    size_t min_terms = 2;
    size_t sections = 3;
    size_t tail = 3;
    size_t ctx = 92928;
    double recall_frac = 0.10;
    context::RecallOptions recall;
    size_t step_cap = 6000;  // SessionStore default
};

json ranked_json(const std::vector<context::RecallHit>& hits, const std::vector<context::Section>& cand, size_t n) {
    json out = json::array();
    for (size_t i = 0; i < hits.size() && i < n; i++) {
        const auto& s = cand[hits[i].cand];
        out.push_back({{"first", s.first}, {"last", s.last}, {"cover", hits[i].cover}, {"matched", hits[i].matched}});
    }
    return out;
}

// Same selection loop as update_recall (compact_head.cpp): a section whose text would not fit the budget is skipped
json run_query(const std::string& text, const std::vector<context::Message>& msgs,
               const std::vector<context::Section>& cand, const std::vector<std::vector<std::string>>& terms,
               const Opts& o, const context::TokenCounter& count) {
    std::vector<const std::vector<std::string>*> docs;
    docs.reserve(terms.size());
    for (const auto& t : terms) docs.push_back(&t);
    const auto hits = context::recall_hits(docs, text, o.cover, o.min_terms, o.recall);
    const size_t budget = static_cast<size_t>(o.recall_frac * static_cast<double>(o.ctx));
    const size_t cap = std::max<size_t>(budget / o.sections, 1);
    json taken = json::array();
    size_t used = 0;
    for (const auto& h : hits) {
        if (taken.size() >= o.sections || used >= budget) break;
        const auto& s = cand[h.cand];
        std::string orig;
        for (size_t i = s.first; i < s.last; i++) orig += context::transcript(msgs[i], 1500);
        const size_t n =
            std::min(count(orig), cap);  // over the cap the engine sends the summary or a clip of that size
        if (used + n > budget) continue;
        used += n;
        taken.push_back(
            {{"first", s.first}, {"last", s.last}, {"cover", h.cover}, {"matched", h.matched}, {"tokens", n}});
    }
    return {{"taken", taken}, {"ranked", ranked_json(hits, cand, 30)}, {"tokens", used}};
}

bool set_option(Opts& o, const std::string& k, double v) {
    const std::map<std::string, std::function<void()>> setters = {
        {"--cover", [&] { o.cover = v; }},
        {"--min-terms", [&] { o.min_terms = static_cast<size_t>(v); }},
        {"--sections", [&] { o.sections = static_cast<size_t>(v); }},
        {"--tail", [&] { o.tail = static_cast<size_t>(v); }},
        {"--ctx", [&] { o.ctx = static_cast<size_t>(v); }},
        {"--split-identifiers", [&] { o.recall.words.split_identifiers = v != 0; }},
        {"--stem", [&] { o.recall.words.stem = v != 0; }},
        {"--german", [&] { o.recall.words.german = v != 0; }},
        {"--cover-known", [&] { o.recall.cover_known_only = v != 0; }},
    };
    const auto it = setters.find(k);
    if (it == setters.end()) return false;
    it->second();
    return true;
}

std::vector<context::Message> read_messages(const json& cases, const std::string& scratch) {
    std::ofstream(scratch) << cases.at("messages").dump();
    auto msgs = replay::load_messages(scratch);
    std::remove(scratch.c_str());
    return msgs;
}

}  // namespace

int run(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: tona-recall-probe CASES.json OUT.json [--cover X] [--min-terms N] ...\n");
        return 2;
    }
    Opts o;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!set_option(o, argv[i], std::strtod(argv[i + 1], nullptr))) return 2;
    }
    std::ifstream in(argv[1]);
    if (!in) return 1;
    const json cases = json::parse(in);
    const auto msgs = read_messages(cases, std::string(argv[2]) + ".msgs");
    const auto count = replay::estimator(4.0);
    std::vector<uint64_t> hashes;
    std::vector<size_t> tokens;
    hashes.reserve(msgs.size());
    tokens.reserve(msgs.size());
    for (const auto& m : msgs) {
        hashes.push_back(context::hash_message(m));
        tokens.push_back(context::message_tokens(m, count));
    }
    auto sections = context::split_sections(msgs, hashes, tokens, context::body_start(msgs), o.step_cap);
    const size_t keep = sections.size() > o.tail ? sections.size() - o.tail : 0;
    sections.resize(keep);
    std::vector<std::vector<std::string>> terms;
    terms.reserve(sections.size());
    for (const auto& s : sections) terms.push_back(context::section_terms(msgs, s.first, s.last, o.recall.words));

    json out = {{"sections", sections.size()}, {"queries", json::array()}};
    for (const auto& q : cases.at("queries")) {
        json r = run_query(q.at("text"), msgs, sections, terms, o, count);
        r["id"] = q.at("id");
        out["queries"].push_back(std::move(r));
    }
    out["section_list"] = json::array();
    for (const auto& s : sections) out["section_list"].push_back({{"first", s.first}, {"last", s.last}});
    std::ofstream(argv[2]) << out.dump();
    return 0;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tona-recall-probe: %s\n", e.what());
        return 1;
    }
}
