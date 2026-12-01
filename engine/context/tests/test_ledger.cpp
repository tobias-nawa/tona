#include <fstream>

#include "context/compactor.h"
#include "context/evergreen.h"
#include "context/ledger_graph.h"
#include "context/session.h"
#include "context/summary.h"
#include "testing/test_support.h"

using namespace tona::context;

namespace {

void test_ledger_graph_back(const Evergreen& ev);

void test_ledger_scope_duplicate_and_conflict() {
    Evergreen e;
    EXPECT(e.apply("+ decision: the header colour is blue\n+ decision: the header colour is blue.", "website", 3) == 1);
    EXPECT(e.apply("+ decision: the header colour is red", "app", 4) == 1);  // same subject, other scope: no conflict
    EXPECT(e.current() == 2 && e.items()[0].status == "current" && e.items()[1].status == "current");
    EXPECT(e.render().contains("### website\n- [decision] the header colour is blue") &&
           e.render().contains("### app\n- [decision] the header colour is red"));
    // Same scope, similar wording, other value: both stay, marked, the agent is told to ask
    EXPECT(e.apply("+ decision: the header colour is green", "website", 7) == 1);
    EXPECT(e.items()[0].status == "conflict" && e.items()[2].status == "conflict" && e.items()[0].link == "E3");
    EXPECT(e.render().contains("possible conflict with E3: ask the user"));
    EXPECT(e.items()[0].history.size() == 2 && e.listing().contains("E1 [decision] (website)"));
    // The explicit replace of the model works on a conflicting entry too, and it keeps the scope
    EXPECT(e.apply("~ E3: the header colour is green, final", "", 9) == 1);
    EXPECT(e.items()[2].status == "superseded" && e.items()[3].scope == "website" && e.items()[3].turn == 9);
    EXPECT(e.items()[0].status == "current" && e.items()[0].link.empty());
}

void test_ledger_scope_prefix_shown_once() {
    Evergreen f;
    // The model copies the "(scope) " prefix of the listing into the text: shown once
    EXPECT(f.apply("+ rule: (docs) never use tabs", "docs", 5) == 1 &&
           f.render().contains("### docs\n- [rule] never use tabs"));
    EXPECT(!f.render().contains("(docs) (docs)") && !f.render().contains("- [rule] (docs)"));
}

// The demo document of tools/compaction/ledger_graph.py (synthetic): scope tree, one superseded and one conflicting
// pair, a moved and a duplicate entry. The ledger takes it in, prints only what is in force per scope and gives the
// same document back.
void test_ledger_graph_demo_document(const std::string& data_dir) {
    std::ifstream in(data_dir + "/compaction/demo-ledger.json");
    const json doc = json::parse(in);
    const Evergreen ev = ledger_from_graph(doc);
    EXPECT(ev.items().size() == 7);
    EXPECT(ev.items()[0].scope == "ledgerd > checkout > store" && ev.items()[0].status == "superseded");
    EXPECT(ev.items()[0].link == "E2" && ev.items()[1].status == "current");
    EXPECT(ev.items()[4].scope == "app > theme" && ev.items()[4].status == "moved");
    EXPECT(ev.items()[5].status == "conflict" && ev.items()[6].status == "conflict");
    const std::string text = ev.render();
    EXPECT(text.contains("### ledgerd > checkout > store\n"));
    EXPECT(text.contains("half-up (replaces: half-even)"));  // what is outdated is named
    EXPECT(!text.contains("- [decision] half-even"));        // the superseded value is not printed as in force
    EXPECT(text.contains("possible conflict with E7") && text.contains("possible conflict with E6"));
    EXPECT(!text.contains("teal") && !text.contains("blue"));  // moved and duplicate entries are not in force
    test_ledger_graph_back(ev);
}

void test_ledger_graph_back(const Evergreen& ev) {
    const json back = ledger_to_graph(ev);
    EXPECT(back["format"] == "lookback-ledger-graph/1" && back["entries"].size() == 7);
    EXPECT(back["entries"][0]["superseded_by"] == "e2" && back["entries"][1]["status"] == "new");
    EXPECT(back["entries"][5]["conflicts_with"][0] == "e7");
    bool contains_edge = false, supersede_edge = false;
    for (const auto& e : back["edges"]) {
        contains_edge = contains_edge || e["kind"] == "contains";
        supersede_edge = supersede_edge || (e["kind"] == "superseded_by" && e["from"] == "e1" && e["to"] == "e2");
    }
    EXPECT(contains_edge && supersede_edge);
    // A ledger built by edits comes out as a document and back with the same entries
    Evergreen live;
    live.apply("+ decision: rounding is half-even", "ledgerd > store", 1);
    live.apply("~ E1: rounding is half-up", "", 5);
    const Evergreen again = ledger_from_graph(ledger_to_graph(live));
    EXPECT(again.items().size() == 2 && again.items()[0].status == "superseded" && again.items()[0].link == "E2");
    EXPECT(again.render() == live.render());
    EXPECT(ledger_from_graph(json::object()).items().empty());
}

// The review at compaction: the overview comes first in the context, the edit lines correct the ledger, "- E2: why"
// closes an entry by its id
void test_review_overview_and_edits() {
    const auto req = review_request("old history", "draft text", 300);
    EXPECT(req[0].content.contains("MISSING") && req[0].content.contains("OUTDATED") && req[0].content.contains("300"));
    EXPECT(req[1].content.contains("draft text") && req[1].content.contains("old history"));
    const ParsedReview ok = parse_review(
        "OVERVIEW\nBuild ledgerd; reports are done, tests are green.\nEDITS\n+ rule: use Decimal\n- E1: outdated\n");
    EXPECT(ok.ok && ok.overview.starts_with("Build ledgerd") && ok.edits.contains("+ rule: use Decimal"));
    EXPECT(parse_review("OVERVIEW\nA long enough overview of the session.\nEDITS\nNONE").edits.empty());
    EXPECT(!parse_review("no sections here").ok);
    Evergreen ev;
    ev.apply("+ decision: limit is 100\n+ open: write tests", "", 1);
    EXPECT(ev.apply(ok.edits, "", 2) == 2 && ev.items()[0].status == "closed" &&
           ev.render().contains("[rule] use Decimal"));
    SessionStore st(2, 6000);
    std::vector<Message> h{{"user", "task one", "", {}}, {"assistant", "done", "", {}}};
    const Snapshot snap = st.observe(h, [](const std::string& t) { return t.size() / 4; });
    EXPECT(st.store_review(snap.id, "Overview of the session now.", "+ goal: ship it") == 1);
    EXPECT(st.observe(h, [](const std::string& t) { return t.size() / 4; }).review.starts_with("Overview of"));
    EXPECT(st.store_review(999, "x", "") == -1);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string data_dir = argc > 1 ? argv[1] : "engine/testing/data";
    return tona::test::run("test_ledger", [&] {
        test_ledger_scope_duplicate_and_conflict();
        test_ledger_scope_prefix_shown_once();
        test_ledger_graph_demo_document(data_dir);
        test_review_overview_and_edits();
    });
}
