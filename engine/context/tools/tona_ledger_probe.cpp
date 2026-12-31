// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the prompt carries of the ledger (#1637): feeds a session with decisions through the store, compacts it as the
// hook does, and writes the prompts for questions asked about single decisions.
// Usage: tona-ledger-probe CASES.json OUT.json --ctx N [--mode event|later] [--cpt X] [--recall on|off]
//   CASES.json: {"messages": [...], "diffs": {"<marker>": "<ledger diff JSON>"}, "questions": [{"id", "text"}],
//   "neutral": "text"}. A section whose first user message holds "[<marker>]" gets that diff when its summary is
//   stored. Mode event: the question is the newest message when the history is compacted. Mode later: another
//   question, "neutral", causes the compaction; the question follows it in the same session.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>

#include "context/compactor.h"
#include "context/session/session.h"
#include "context/tools/compact_replay/replay_io.h"
#if __has_include("context/compact_notes.h")
#include "context/compact_notes.h"
#define TONA_PROBE_HAS_NOTES 1
#endif

namespace {

using namespace tona;
using context::Message;
using replay::json;

struct Probe {
    json cases;
    context::CompactParams p;
    context::TokenCounter count;
    std::vector<Message> history;

    // Gives every closed section the summary and the ledger diff that the case file holds for it
    void summarize(context::SessionStore& store, std::vector<Message>& msgs) const {
        store.observe(msgs, count);
        const auto& diffs = cases.at("diffs");
        while (const auto w = store.next_work()) {
            std::string diff;
            const std::string& first = w->msgs.front().content;
            for (const auto& [marker, text] : diffs.items()) {
                if (first.contains("[" + marker + "]")) diff = text.get<std::string>();
            }
            context::SectionSummary sm;
            sm.text = "Earlier section.";
            sm.model = true;
            store.store_summary(w->session, w->key, std::move(sm), diff);
        }
    }

    // One request as the hook sends it
    context::Compacted request(context::SessionStore& store, const std::vector<Message>& msgs) const {
        const context::Snapshot snap = store.observe(msgs, count);
        context::Compacted c = context::compact(snap, msgs, 0, p, count);
        if (c.fresh) store.set_frozen(snap.id, c.frozen);
        if (c.recall_changed && (!c.fresh || !c.recalled.keys.empty()))
            store.set_recalled(snap.id, c.recalled, snap.hashes.size(),
                               context::prefix_hash(snap.hashes, snap.hashes.size()));
        store.set_shape(snap.id, c.shape);
        return c;
    }

    json run_question(const json& q, bool later) const {
        context::SessionStore store(4, 6000);
        std::vector<Message> msgs = history;
        summarize(store, msgs);
        const auto ask = [&](const std::string& text) {
            msgs.push_back({"user", text, "", {}});
            return request(store, msgs);
        };
        context::Compacted c;
        if (later) {
            c = ask(cases.value("neutral", std::string("Please continue.")));
            msgs.push_back({"assistant", "Understood.", "", {}});
        }
        c = ask(q.at("text").get<std::string>());
        const std::vector<Message>& sent = c.rewritten ? c.msgs : msgs;
        json out = {{"id", q.at("id")},
                    {"messages", replay::to_json(sent)},
                    {"tokens", c.prompt_tokens},
                    {"fresh", c.fresh},
                    {"guard_added", c.guard.added}};
#ifdef TONA_PROBE_HAS_NOTES
        out["notes"] = c.shape.notes.size();
        json items = json::array();
        const auto snapshot = store.observe(msgs, count);  // named: gcc 14 does not extend a temporary in a range
        for (const auto& it : snapshot.ledger.items())
            if (it.status == context::LedgerStatus::Active) items.push_back(it.text);
        out["ledger_texts"] = std::move(items);
        out["note_tokens"] = context::notes_reserved_tokens(c.shape);
#endif
        return out;
    }
};

int run(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(
            stderr,
            "Usage: tona-ledger-probe CASES.json OUT.json --ctx N [--mode event|later] [--cpt X] [--recall on|off]\n");
        return 2;
    }
    Probe pr;
    std::ifstream in(argv[1]);
    if (!in) return 1;
    pr.cases = json::parse(in);
    bool later = false;
    double cpt = 3.0;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        if (k == "--ctx")
            pr.p.n_ctx = static_cast<size_t>(std::strtod(argv[i + 1], nullptr));
        else if (k == "--mode")
            later = std::string(argv[i + 1]) == "later";
        else if (k == "--cpt")
            cpt = std::strtod(argv[i + 1], nullptr);
        else if (k == "--recall")
            pr.p.recall = std::string(argv[i + 1]) != "off";
        else
            return 2;
    }
    pr.count = replay::estimator(cpt);
    pr.p.mask_tools = false;
    pr.p.reserved_output_tokens = 512;
    const auto msgs_path = std::string(argv[1]) + ".history.json";
    std::ofstream(msgs_path) << pr.cases.at("messages").dump();
    pr.history = replay::load_messages(msgs_path);
    std::remove(msgs_path.c_str());
    json out = json::array();
    for (const auto& q : pr.cases.at("questions")) out.push_back(pr.run_question(q, later));
    std::ofstream(argv[2]) << out.dump();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tona-ledger-probe: %s\n", e.what());
        return 1;
    }
}
