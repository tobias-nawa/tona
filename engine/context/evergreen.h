// Decision ledger (the evergreen list of #111): the task goal, rules and constraints of the user, decisions taken, open
// items. Ranking never drops it, it comes first in the budget. The model edits it in the same idle pass that summarizes
// a section. Nothing is deleted by an edit: a changed or removed entry is marked, the prompt shows only current
// entries, and an add that looks like an existing entry of the same scope keeps both, marked as a possible conflict.
#pragma once

#include <string>
#include <vector>

#include "context/text.h"

namespace tona::context {

struct EvItem {
    std::string id;    // "E1", "E2", ...: stable, the model refers to it
    std::string kind;  // goal, rule, decision, open
    std::string text;
    std::string scope;               // scope path "product > module > part" ("website > start page"), empty if unknown
    std::string status = "current";  // current, superseded, closed, conflict
    std::string link;                // superseded: the entry that replaces it; conflict: the other entry
    int turn = 0;                    // number of the section the entry came from
    std::vector<std::string> history;
    std::string subject;  // what the entry is about ("rounding"); empty: the kind
};

class Evergreen {
public:
    // Edit lines as the summarizer writes them: "+ kind: text" adds, "~ E3: text" replaces (E3 is marked superseded),
    // "- E3" closes. Lines that do not parse are ignored. Returns the number of edits applied. scope and turn say where
    // new entries come from.
    int apply(const std::string& edits, const std::string& scope = "", int turn = 0);
    // The list as the model sees it ("E1 [goal] ...", one per line), and as it goes into the prompt
    std::string listing() const;
    std::string render() const;
    const std::vector<EvItem>& items() const { return items_; }
    bool empty() const { return items_.empty(); }
    // Until the render has at most max_chars: first the entries that are no longer current, then open items first and
    // the oldest first; goals and rules go last
    void enforce_cap(size_t max_chars);
    // The entries that are in force, in order of their kind (conflicts included)
    size_t current() const;
    // The whole list in, for the graph format (ledger_graph.h); ids stay, the next free id follows the highest
    void set_items(std::vector<EvItem> items);

private:
    static bool is_current(const EvItem& e) { return e.status == "current" || e.status == "conflict"; }
    EvItem* find(const std::string& id);
    const EvItem* replaced(const EvItem& e) const;  // the entry that this one superseded, if any
    bool add(const std::string& kind, const std::string& text, const std::string& scope, int turn);
    bool replace(const std::string& id, const std::string& text, const std::string& scope, int turn);
    std::vector<EvItem> items_;
    int next_ = 1;
};

}  // namespace tona::context
