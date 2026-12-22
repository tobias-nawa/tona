// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Offline recall probe for Lookback (#1637): which archived sections does the word search bring back for a request?
// Usage: tona-recall-probe CASES.json OUT.json [--cover X] [--min-terms N] [--sections N] [--tail N] [--ctx N]
//   [--split-identifiers 0|1] [--stem 0|1] [--unicode 0|1] [--shared-start 0|1] [--contained 0|1] [--cover-known 0|1]
//   (options, each off by default) CASES.json: {"messages": [...], "queries": [{"id": "...", "text": "..."}]}, messages
//   as tona-compact-replay reads them. Sections are cut as the engine cuts them; the last --tail sections stay out as
//   the verbatim tail, all earlier closed sections are archived and searched with recall_hits on the engine's term
//   sets. A query with "auto": true takes its text as the engine does (the newest user message and what follows it)
//   and "query_in_messages": true in the case file says that this message is the last user message of "messages"
//   (--request-weight 1 then leaves it out of the word statistics of the earlier requests). Optional: "extra_terms":
//   {"<section index>": ["word", ...]} adds search-only words to a section, and a query may carry "alts": {"<word>":
//   ["other", ...]} with "alt_weight" in the case file (other words for a query word). OUT.json: per query the sections
//   that update_recall would take (up to --sections, within the recall budget of recall_frac * --ctx) with first/last
//   message, cover, matched terms and tokens added, plus the ranked top 30 and the list of archived sections
//   (section_list).
#include <algorithm>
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
    bool request_weight = false;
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
struct Archive {
    const std::vector<context::Message>& msgs;
    const std::vector<context::Section>& cand;
    const std::vector<std::vector<std::string>>& terms;
};

json run_query(const std::string& text, const Archive& arc, const Opts& o, const context::RecallOptions& recall,
               const context::TokenCounter& count) {
    const auto& msgs = arc.msgs;
    const auto& cand = arc.cand;
    const auto& terms = arc.terms;
    std::vector<const std::vector<std::string>*> docs;
    docs.reserve(terms.size());
    for (const auto& t : terms) docs.push_back(&t);
    const auto hits = context::recall_hits(docs, text, o.cover, o.min_terms, recall);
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
        {"--unicode", [&] { o.recall.words.unicode = v != 0; }},
        {"--shared-start", [&] { o.recall.shared_start = v != 0; }},
        {"--contained", [&] { o.recall.contained = v != 0; }},
        {"--cover-known", [&] { o.recall.cover_known_only = v != 0; }},
        {"--unknown-weight", [&] { o.recall.unknown_weight = v; }},
        {"--request-weight", [&] { o.request_weight = v != 0; }},
    };
    const auto it = setters.find(k);
    if (it == setters.end()) return false;
    it->second();
    return true;
}

// Search-only words of a section go through the same term pipeline as its text
void add_extra_terms(const json& cases, const context::TermOptions& words,
                     std::vector<std::vector<std::string>>& terms) {
    if (!cases.contains("extra_terms")) return;
    for (const auto& [key, list] : cases.at("extra_terms").items()) {
        const size_t idx = std::strtoul(key.c_str(), nullptr, 10);
        if (idx >= terms.size()) continue;
        for (const auto& w : list) {
            for (auto& t : context::terms(w.get<std::string>(), words)) terms[idx].push_back(std::move(t));
        }
        std::sort(terms[idx].begin(), terms[idx].end());
        terms[idx].erase(std::unique(terms[idx].begin(), terms[idx].end()), terms[idx].end());
    }
}

// The options of one query: the alternatives are keyed by the processed form of the query word
context::RecallOptions query_options(const json& q, const context::RecallOptions& base, double weight) {
    context::RecallOptions r = base;
    r.alt_weight = weight;
    if (!q.contains("alts")) return r;
    for (const auto& [word, list] : q.at("alts").items()) {
        const auto key = context::terms(word, base.words);
        if (key.size() != 1) continue;
        for (const auto& a : list) {
            for (auto& t : context::terms(a.get<std::string>(), base.words))
                r.alternatives[key[0]].push_back(std::move(t));
        }
    }
    return r;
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
    add_extra_terms(cases, o.recall.words, terms);
    const double alt_weight = cases.value("alt_weight", 0.6);

    json out = {{"sections", sections.size()}, {"queries", json::array()}};
    const Archive arc{msgs, sections, terms};
    std::vector<std::vector<std::string>> requests;
    std::unordered_map<std::string, double> scale;
    for (const auto& [w, v] : cases.value("word_scale", json::object()).items()) scale[w] = v.get<double>();
    if (o.request_weight)
        requests = context::request_term_sets(msgs, o.recall.words, cases.value("query_in_messages", false));
    for (const auto& q : cases.at("queries")) {
        context::RecallOptions ro = query_options(q, o.recall, alt_weight);
        if (o.request_weight) ro.requests = &requests;
        ro.word_scale = scale.empty() ? nullptr : &scale;
        ro.scale_unseen_only = cases.value("word_scale_unseen", false);
        const std::string text =
            q.value("auto", false) ? context::current_request(msgs) : q.at("text").get<std::string>();
        json r = run_query(text, arc, o, ro, count);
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
