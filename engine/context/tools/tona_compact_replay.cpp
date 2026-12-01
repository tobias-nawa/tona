// Replay rig of the context module: feeds a recorded session to a compaction variant request by request and writes
// every compaction as a file the probes score (tools/compaction/probes.py).
//   tona-compact-replay --messages M.json --out DIR --variant engine|digest|recency|harness|mask|none
//       [--from I] [--to J] [--stride K] [--n-ctx N] [--overhead T] [--chars-per-token R] [--server HOST:PORT]
//       [--labels FILE] [--trigger F] [--head F] [--tail F] [--weights REL,AGE,TREND,IMP,STALE,REFETCH,OPEN,RATING]
//       [--mmr F] [--knapsack 0|1]
//       [--dump-features FILE] [--step-tokens N] [--max-events N] [--summary-cache DIR] [--budget TOKENS] [--keep-tail
//       TOKENS (harness)] [--digest FRACTION_OF_SUMMARY_BUDGET] [--review 1]
// Variants that need the model (engine, harness) call the chat endpoint of --server; digest uses the
// extractive summaries only, mask and none need nothing.
#include <cstdio>
#include <cstdlib>
#include <exception>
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
    for (int i = 1; i + 1 < argc; i += 2) a.kv[std::string(argv[i]).substr(2)] = argv[i + 1];
    return a;
}

struct Run {
    Args a;
    std::string variant, out_dir;
    std::vector<Message> msgs;
    std::unique_ptr<replay::ModelClient> model;
    context::TokenCounter count;
    size_t n_ctx = 131072, overhead = 15000;
    std::set<size_t> checkpoints;  // request boundaries from --labels
    int events = 0;
    double model_s = 0;
    int model_calls = 0;
    json review = json::object();  // log of the review of the last compaction (--review 1)
};

void write_event(Run& r, size_t end, const std::vector<Message>& out, const json& meta) {
    json e = meta;
    e["variant"] = r.variant, e["end"] = end, e["n_ctx"] = r.n_ctx, e["messages"] = replay::to_json(out);
    char name[64];
    std::snprintf(name, sizeof name, "/event-%04d.json", r.events++);
    std::ofstream(r.out_dir + name) << e.dump();
}

// The model answers one summary request; digests when there is no model
std::string ask(Run& r, const context::SummaryWork& w) {
    if (!r.model || r.variant == "digest") return "";
    double s = 0;
    const auto reply = r.model->chat(context::summary_request(w.msgs, w.evergreen_listing, 12000, w.previous), 600, s);
    r.model_s += s, r.model_calls++;
    return reply;
}

// Folds every summarized section into the rolling overview, the model writes each step (ablation: --digest)
void fold_digest(Run& r, context::SessionStore& store, size_t max_words) {
    while (const auto w = store.next_digest_work()) {
        double s = 0;
        std::string out;
        if (r.model) out = r.model->chat(context::digest_request(w->digest, w->section_summary, max_words), 700, s);
        r.model_s += s, r.model_calls++;
        store.store_digest(w->session, out.empty() ? w->digest : out, w->sections);
    }
}

void summarize_all(Run& r, context::SessionStore& store) {
    while (const auto w = store.next_work()) {
        std::string reply;
        if (w->tokens >= 300) reply = ask(r, *w);
        context::SummaryResult res = context::finish_summary(reply, w->msgs);
        store.store_summary(w->session, w->key, {res.text, 0, res.rating, res.model, res.scope}, res.edits, 4000);
    }
}

context::CompactParams params_of(const Run& r) {
    context::CompactParams p;
    p.n_ctx = r.n_ctx;
    p.trigger = r.a.num("trigger", p.trigger), p.summary_frac = r.a.num("head", p.summary_frac);
    p.tail_frac = r.a.num("tail", p.tail_frac), p.ranking = r.variant != "recency";
    // --budget N: the rewritten history (without the overhead) holds N tokens, split like the defaults, 44 % summaries
    // and 56 % verbatim tail; the equal-budget comparison against a harness compaction of the same size
    if (const double budget = r.a.num("budget", 0); budget > 0) {
        p.summary_frac = 0.44 * budget / (double)r.n_ctx, p.tail_frac = 0.56 * budget / (double)r.n_ctx;
    }
    const std::string w = r.a.str("weights");
    auto& x = p.weights;
    if (!w.empty()) {
        double* const fields[] = {&x.relevance, &x.age,     &x.trending, &x.importance,
                                  &x.stale,     &x.refetch, &x.open,     &x.rating};
        const char* at = w.c_str();
        for (double* f : fields) {
            char* end = nullptr;
            *f = std::strtod(at, &end);
            if (end == at) break;
            at = *end == ',' ? end + 1 : end;
        }
    }
    x.mmr = r.a.num("mmr", x.mmr), x.knapsack = r.a.num("knapsack", 1) != 0;
    p.dump_features = r.a.str("dump-features");
    p.digest_frac = r.a.num("digest", p.digest_frac);
    return p;
}

// The request boundaries to replay: every `stride` messages and the checkpoints of the labels
std::vector<size_t> request_ends(const Run& r, size_t from, size_t to, size_t stride) {
    std::set<size_t> ends(r.checkpoints.begin(), r.checkpoints.end());
    for (size_t e = from; e <= to; e += stride) {
        size_t end = e;
        while (end < r.msgs.size() && r.msgs[end - 1].role == "assistant") end++;
        ends.insert(end);
    }
    return {ends.begin(), ends.end()};
}

std::vector<Message> history(const Run& r, size_t end) { return {r.msgs.begin(), r.msgs.begin() + (ptrdiff_t)end}; }

// Draft and verify: the model sees the old history and the engine's draft of the context, writes an overview and
// edits against the draft; the edits go to the ledger, the overview into the session. Logged for the event.
void review_compaction(Run& r, context::SessionStore& store, const context::Snapshot& snap,
                       const std::vector<Message>& hist, const context::Compacted& c) {
    std::string body, draft;
    for (size_t i = 0; i < c.frozen.cut && i < hist.size(); i++)
        if (hist[i].role != "system") body += context::transcript(hist[i], 2000);
    for (const auto& m : c.frozen.head)
        if (m.content.starts_with("[Context compacted")) draft = m.content;
    double s = 0;
    const std::string reply = r.model->chat(context::review_request(body, draft, 450), 1000, s);
    r.model_s += s, r.model_calls++;
    const context::ParsedReview pr = context::parse_review(reply);
    const int edits = pr.ok ? store.store_review(snap.id, pr.overview, pr.edits) : 0;
    r.review = {{"review_ok", pr.ok},    {"review_tokens", r.count(reply)},
                {"review_edits", edits}, {"review_overview_tokens", r.count(pr.overview)},
                {"review_seconds", s},   {"review_reply", reply}};
}

void run_engine(Run& r, const std::vector<size_t>& ends, size_t max_events) {
    context::SessionStore store(2, (size_t)r.a.num("step-tokens", 6000));
    const auto p = params_of(r);
    for (const size_t end : ends) {
        if ((int)max_events <= r.events) break;
        const std::vector<Message> hist = history(r, end);
        context::Snapshot snap = store.observe(hist, r.count);
        summarize_all(r, store);
        if (p.digest_frac > 0) fold_digest(r, store, (size_t)(0.6 * p.digest_frac * p.summary_frac * (double)r.n_ctx));
        snap = store.observe(hist, r.count);
        context::Compacted c = context::compact(snap, hist, r.overhead, p, r.count);
        if (r.a.num("review", 0) != 0 && r.model && c.fresh) {
            review_compaction(r, store, snap, hist, c);
            snap = store.observe(hist, r.count);
            c = context::compact(snap, hist, r.overhead, p, r.count);
        }
        if (c.recall_changed && !c.fresh) store.set_recalled(snap.id, c.recalled);
        const bool check = r.checkpoints.contains(end);
        if (!c.fresh && !check) continue;
        if (c.fresh) store.set_frozen(snap.id, c.frozen);
        write_event(r, end, c.msgs,
                    {{"tokens", c.prompt_tokens},
                     {"checkpoint", check},
                     {"recalled_sections", c.recalled.keys.size()},
                     {"sections_old", c.sections_old},
                     {"sections_kept", c.sections_kept},
                     {"digests", c.digests},
                     {"model_s", r.model_s},
                     {"model_calls", r.model_calls},
                     {"evergreen", snap.evergreen.render()},
                     {"review", r.review}});
    }
}

void run_harness(Run& r, const std::vector<size_t>& ends, size_t max_events) {
    replay::VariantConfig cfg;
    cfg.n_ctx = r.n_ctx, cfg.overhead = r.overhead, cfg.trigger = r.a.num("trigger", 0.9),
    cfg.keep_tail = (size_t)r.a.num("keep-tail", 20000), cfg.summary_tokens = (int)r.a.num("summary-tokens", 3000);
    replay::HarnessSim sim(cfg, r.model.get(), r.count);
    for (const size_t end : ends) {
        if ((int)max_events <= r.events) break;
        const std::vector<Message> hist = history(r, end);
        const bool fresh = sim.step(hist), check = r.checkpoints.contains(end);
        if (fresh)
            write_event(r, end, sim.event().msgs, {{"tokens", sim.event().tokens}, {"stall_s", sim.event().stall_s}});
        else if (check)
            write_event(r, end, sim.current(hist), {{"tokens", sim.event().tokens}, {"checkpoint", true}});
    }
}

void run_mask(Run& r, const std::vector<size_t>& ends, size_t max_events) {
    const size_t trigger = (size_t)(r.a.num("trigger", 0.9) * (double)r.n_ctx), target = r.n_ctx / 2;
    size_t removed = 0;  // tokens earlier events took out; the harness keeps its masked history
    for (const size_t end : ends) {
        if ((int)max_events <= r.events) break;
        const std::vector<Message> hist = history(r, end);
        size_t all = r.overhead;
        for (const auto& m : hist) all += 6 + r.count(m.content);
        const bool over = all - std::min(all, removed) > trigger, check = r.checkpoints.contains(end);
        if (!over && !check) continue;
        const size_t budget = over ? (target > r.overhead ? target - r.overhead : 0) : all;
        const auto out = replay::mask_observations(hist, 10, budget, r.count);
        if (over) removed = all - std::min(all, target);
        write_event(r, end, out, {{"tokens", over ? target : all}, {"checkpoint", check}});
    }
}

// The uncompacted history at the checkpoints (the reference of the probes)
void run_none(Run& r, const std::vector<size_t>& ends, size_t max_events) {
    for (const size_t end : ends)
        if (r.checkpoints.contains(end) && (int)max_events > r.events)
            write_event(r, end, history(r, end), {{"checkpoint", true}});
}

// The model client: a server (--server HOST:PORT), the summary cache (--summary-cache DIR), or both. With only the
// cache every answer must be in it: a miss fails, so a run without a GPU cannot silently fall back to digests.
void open_model(Run& r) {
    const std::string s = r.a.str("server"), dir = r.a.str("summary-cache");
    if (s.empty() && dir.empty()) return;
    const size_t c = s.find(':');
    r.model = s.empty() ? std::make_unique<replay::ModelClient>("", 0)
                        : std::make_unique<replay::ModelClient>(s.substr(0, c),
                                                                (int)std::strtol(s.substr(c + 1).c_str(), nullptr, 10));
    if (!dir.empty()) {
        std::filesystem::create_directories(dir);
        r.model->set_cache(dir);
    }
}

int run(int argc, char** argv) {
    Run r;
    r.a = parse_args(argc, argv);
    r.variant = r.a.str("variant", "engine"), r.out_dir = r.a.str("out");
    if (r.a.str("messages").empty() || r.out_dir.empty()) {
        std::fprintf(stderr, "usage: tona-compact-replay --messages M.json --out DIR --variant NAME [options]\n");
        return 2;
    }
    std::filesystem::create_directories(r.out_dir);
    r.msgs = replay::load_messages(r.a.str("messages"));
    r.count = replay::estimator(r.a.num("chars-per-token", 3.6));
    if (const std::string lf = r.a.str("labels"); !lf.empty()) {
        std::ifstream in(lf);
        for (const auto& c : replay::json::parse(in).value("checkpoints", replay::json::array()))
            r.checkpoints.insert(c.value("end", (size_t)0));
    }
    r.n_ctx = (size_t)r.a.num("n-ctx", 131072), r.overhead = (size_t)r.a.num("overhead", 15000);
    open_model(r);
    const size_t from = (size_t)r.a.num("from", 2), to = std::min(r.msgs.size(), (size_t)r.a.num("to", 1e12));
    const size_t stride = (size_t)r.a.num("stride", 20), max_events = (size_t)r.a.num("max-events", 1000);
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
