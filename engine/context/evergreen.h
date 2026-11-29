// Evergreen store: a short list that ranking never drops: the task goal, rules and constraints of the user,
// decisions taken, open items. The model edits it in the same idle pass that summarizes a section.
#pragma once

#include <string>
#include <vector>

#include "context/text.h"

namespace tona::context {

struct EvItem {
    std::string id;    // "E1", "E2", ...: stable, the model refers to it
    std::string kind;  // goal, rule, decision, open
    std::string text;
};

class Evergreen {
public:
    // Edit lines as the summarizer writes them: "+ kind: text" adds, "~ E3: text" changes, "- E3" removes. Lines that
    // do not parse are ignored. Returns the number of edits applied.
    int apply(const std::string& edits);
    // The list as the model sees it ("E1 [goal] ...", one per line), and as it goes into the prompt
    std::string listing() const;
    std::string render() const;
    const std::vector<EvItem>& items() const { return items_; }
    bool empty() const { return items_.empty(); }
    // Drops items, open items first and the oldest first, until the render has at most max_chars; goals and rules
    // are dropped last
    void enforce_cap(size_t max_chars);

private:
    std::vector<EvItem> items_;
    int next_ = 1;
};

}  // namespace tona::context
