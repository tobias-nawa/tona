// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Replay rig for Lookback v2 (#74): feeds a session to a compaction variant and writes event JSON files for
// tools/compaction/probes.py, review_build.py, and run_b3_ab.py.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>

#include "context/compactor.h"
#include "context/summary.h"
#include "context/tools/compact_replay/replay_variants.h"

namespace {

using namespace tona;
using context::Message;
using replay::json;

struct Args {
    std::map<std::string, std::string> kv;
    std::string str(const char* k, const std::string& d = "") const {
        const auto it = kv.find(k);
        return it == kv.end() ? d : it->second;
    }
    double num(const char* k, double d) const {
        const auto it = kv.find(k);
        return it == kv.end() ? d : std::strtod(it->second.c_str(), nullptr);
    }
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string key = argv[i];
        if (key.starts_with("--")) key = key.substr(2);
        a.kv[key] = argv[i + 1];
    }
    return a;
}

struct Run {
    Args a;
    std::string variant;
    std::string out_dir;
    std::vector<Message> msgs;
    std::unique_ptr<replay::ModelClient> model;
    context::TokenCounter count;
    size_t n_ctx = 131072;
    size_t overhead = 15000;
    std::set<size_t> checkpoints;
    int events = 0;
    double model_s = 0.0;
    int model_calls = 0;
};

void write_event(Run& r, size_t end, const std::vector<Message>& out, const json& meta) {
    json e = meta;
    e["variant"] = r.variant;
    e["end"] = end;
    e["n_ctx"] = r.n_ctx;
    e["messages"] = replay::to_json(out);
    char name[64];
    std::snprintf(name, sizeof(name), "/event-%04d.json", r.events++);
    std::ofstream(r.out_dir + name) << e.dump();
}

void summarize_all(Run& r, context::SessionStore& store) {
    const json schema = context::ledger_diff_json_schema();
    while (const auto w = store.next_work()) {
        std::string reply;
        if (r.model && r.variant != "digest" && w->tokens >= 300) {
            double s = 0.0;
            reply = r.model->chat(context::summary_request_in(w->msgs, w->ledger, 12000, w->previous, r.n_ctx, r.count),
                                  context::kSummaryAnswerTokens, s, schema);
            r.model_s += s;
            r.model_calls++;
        }
        context::SectionSummary sm;
        sm.scope = context::scope_of(reply, w->msgs);
        sm.model = !reply.empty();
        const std::string fallback = context::digest(w->msgs);
        if (reply.empty()) {
            sm.text = fallback;
        } else {
            // Preserve deterministic artifact trail even when model emits JSON section_summary
            std::string section_text;
            for (const auto& m : w->msgs) section_text += context::transcript(m, 1500);
            context::Ledger probe;
            const auto diff = probe.apply_json_diff(reply, w->section_id, sm.scope, section_text);
            sm.text = diff.section_summary.empty() ? fallback
                                                   : diff.section_summary + "\n" + context::artifact_trail(w->msgs);
        }
        store.store_summary(w->session, w->key, std::move(sm), reply,
                            {context::ledger_budget_tokens(r.n_ctx), &r.count});
    }
}

context::CompactParams params_of(const Run& r) {
    context::CompactParams p;
    p.n_ctx = r.n_ctx;
    p.trigger = r.a.num("trigger", p.trigger);
    p.summary_frac = r.a.num("head", p.summary_frac);
    p.tail_frac = r.a.num("tail", p.tail_frac);
    p.ranking = (r.variant != "recency");
    p.recall = (r.a.num("recall", 1.0) != 0.0);
    if (const double budget = r.a.num("budget", 0.0); budget > 0.0) {
        p.summary_frac = 0.44 * budget / static_cast<double>(r.n_ctx);
        p.tail_frac = 0.56 * budget / static_cast<double>(r.n_ctx);
    }
    return p;
}

std::vector<size_t> request_ends(const Run& r, size_t from, size_t to, size_t stride) {
    std::set<size_t> pts;
    for (size_t i = from; i <= to; i += std::max<size_t>(1, stride)) pts.insert(i);
    pts.insert(to);
    for (const size_t cp : r.checkpoints) {
        if (cp >= from && cp <= to) pts.insert(cp);
    }
    return {pts.begin(), pts.end()};
}

void run_engine(Run& r, const std::vector<size_t>& ends, size_t max_events) {
    context::SessionStore store(4, static_cast<size_t>(r.a.num("step-tokens", 6000)));
    const context::CompactParams p = params_of(r);
    for (const size_t end : ends) {
        if (static_cast<size_t>(r.events) >= max_events) break;
        const std::vector<Message> prefix(r.msgs.begin(), r.msgs.begin() + static_cast<ptrdiff_t>(end));
        store.observe(prefix, r.count);
        summarize_all(r, store);
        const context::Snapshot snap = store.observe(prefix, r.count);
        const context::Compacted c = context::compact(snap, prefix, r.overhead, p, r.count);
        if (c.recall_changed && !c.fresh)
            store.set_recalled(snap.id, c.recalled, snap.hashes.size(),
                               context::prefix_hash(snap.hashes, snap.hashes.size()));
        if (c.fresh) store.set_frozen(snap.id, c.frozen);
        if (c.fresh || (c.rewritten && r.checkpoints.contains(end))) {
            write_event(r, end, c.msgs,
                        {{"tokens", c.prompt_tokens},
                         {"model_s", r.model_s},
                         {"sections_old", c.sections_old},
                         {"sections_kept", c.sections_kept},
                         {"digests", c.digests}});
        }
    }
}

void run_harness(Run& r, const std::vector<size_t>& ends, size_t max_events) {
    replay::HarnessConfig cfg;
    cfg.n_ctx = r.n_ctx;
    cfg.overhead = r.overhead;
    cfg.trigger = r.a.num("trigger", cfg.trigger);
    const double budget = r.a.num("budget", 0.0);
    if (budget > 0.0) {
        cfg.summary_tokens = static_cast<int>(std::min(3000.0, 0.40 * budget));
        cfg.keep_tail = static_cast<size_t>(std::max(400.0, 0.60 * budget));
    } else {
        cfg.keep_tail = static_cast<size_t>(r.a.num("keep-tail", 8000));
    }
    replay::HarnessSim sim(cfg, r.count, r.model.get());
    for (const size_t end : ends) {
        if (static_cast<size_t>(r.events) >= max_events) break;
        const std::vector<Message> prefix(r.msgs.begin(), r.msgs.begin() + static_cast<ptrdiff_t>(end));
        if (sim.step(prefix)) {
            r.model_s += sim.last().stall_s;
            r.model_calls++;
            write_event(r, end, sim.last().msgs, {{"tokens", sim.last().tokens}, {"stall_s", sim.last().stall_s}});
        }
    }
}

void run_mask(Run& r, const std::vector<size_t>& ends, size_t max_events) {
    const size_t budget = static_cast<size_t>(r.a.num("budget", static_cast<double>(r.n_ctx) * 0.5));
    for (const size_t end : ends) {
        if (static_cast<size_t>(r.events) >= max_events) break;
        const std::vector<Message> prefix(r.msgs.begin(), r.msgs.begin() + static_cast<ptrdiff_t>(end));
        const auto masked = replay::mask_observations(prefix, 6, budget, r.count);
        size_t toks = r.overhead;
        for (const auto& m : masked) toks += context::message_tokens(m, r.count);
        write_event(r, end, masked, {{"tokens", toks}});
    }
}

void run_none(Run& r, const std::vector<size_t>& ends, size_t max_events) {
    for (const size_t end : ends) {
        if (static_cast<size_t>(r.events) >= max_events) break;
        const std::vector<Message> prefix(r.msgs.begin(), r.msgs.begin() + static_cast<ptrdiff_t>(end));
        size_t toks = r.overhead;
        for (const auto& m : prefix) toks += context::message_tokens(m, r.count);
        write_event(r, end, prefix, {{"tokens", toks}});
    }
}

int run(int argc, char** argv) {
    Run r;
    r.a = parse_args(argc, argv);
    r.variant = r.a.str("variant", "engine");
    r.out_dir = r.a.str("out");
    if (r.a.str("messages").empty() || r.out_dir.empty()) {
        std::fprintf(stderr,
                     "Usage: tona-compact-replay --messages M.json --out DIR [--variant engine|digest|harness]\n");
        return 2;
    }
    std::filesystem::create_directories(r.out_dir);
    r.msgs = replay::load_messages(r.a.str("messages"));
    r.count = replay::estimator(r.a.num("chars-per-token", 3.6));
    if (const std::string lf = r.a.str("labels"); !lf.empty()) {
        std::ifstream in(lf);
        for (const auto& c : json::parse(in).value("checkpoints", json::array())) {
            r.checkpoints.insert(c.value("end", size_t{0}));
        }
    }
    r.n_ctx = static_cast<size_t>(r.a.num("n-ctx", 131072));
    r.overhead = static_cast<size_t>(r.a.num("overhead", 15000));
    if (const std::string srv = r.a.str("server"); !srv.empty()) {
        r.model =
            std::make_unique<replay::ModelClient>(srv, r.a.str("summary-cache"), r.a.num("json-schema", 0.0) != 0.0);
    }
    const size_t from = static_cast<size_t>(r.a.num("from", 2));
    const size_t to = std::min(r.msgs.size(), static_cast<size_t>(r.a.num("to", 1e12)));
    const size_t stride = static_cast<size_t>(r.a.num("stride", 20));
    const size_t max_events = static_cast<size_t>(r.a.num("max-events", 1000));
    const auto ends = request_ends(r, from, to, stride);
    if (r.variant == "harness")
        run_harness(r, ends, max_events);
    else if (r.variant == "mask")
        run_mask(r, ends, max_events);
    else if (r.variant == "none")
        run_none(r, ends, max_events);
    else
        run_engine(r, ends, max_events);
    std::fprintf(stderr, "%d events, %d model calls, %.1f s of model time, %d cache hits\n", r.events, r.model_calls,
                 r.model_s, r.model ? r.model->cache_hits() : 0);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tona-compact-replay: %s\n", e.what());
        return 1;
    }
}
