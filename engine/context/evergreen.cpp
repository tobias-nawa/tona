#include "context/evergreen.h"

#include <algorithm>
#include <set>
#include <sstream>

namespace tona::context {

namespace {

// Duplicate from this share of common trigrams, possible conflict from the lower one (same kind and scope, other
// wording): both entries stay, marked. Only the explicit "~ id" of the model replaces an entry; a search hit never does
// (a wrong replace costs as much as a missed one).
constexpr double kDuplicate = 0.85, kConflict = 0.45;

std::string trim(std::string s) {
    const auto issp = [](unsigned char c) { return std::isspace(c); };
    while (!s.empty() && issp(s.back())) s.pop_back();
    size_t b = 0;
    while (b < s.size() && issp(s[b])) b++;
    return s.substr(b);
}

bool valid_kind(const std::string& k) { return k == "goal" || k == "rule" || k == "decision" || k == "open"; }

// Dropping order: open, decision, rule, goal
int drop_rank(const std::string& kind) { return kind == "open" ? 0 : kind == "decision" ? 1 : kind == "rule" ? 2 : 3; }

// The model often copies the listing form instead of the edit form: "+ E4 [decision] text" for "+ decision: text"
// (343 of 721 add lines in the recorded answers, research/measurements/2026-11-30-lookback-model-round.md). Both forms
// are read; the id of a new item is always the next free one.
bool parse_add(const std::string& rest, std::string& kind, std::string& text) {
    const size_t b = rest.find('['), e = rest.find(']', b == std::string::npos ? 0 : b);
    if (b != std::string::npos && b <= 6 && e != std::string::npos) {
        kind = trim(rest.substr(b + 1, e - b - 1)), text = trim(rest.substr(e + 1));
        return valid_kind(kind) && !text.empty();
    }
    const size_t colon = rest.find(':');
    if (colon == std::string::npos) return false;
    kind = trim(rest.substr(0, colon)), text = trim(rest.substr(colon + 1));
    return valid_kind(kind) && !text.empty();
}

// Share of the character trigrams that two texts have in common
double trigram_similarity(const std::string& a, const std::string& b) {
    const auto grams = [](const std::string& t) {
        std::set<std::string> g;
        std::string low;
        for (const char c : t) low += std::isalnum((unsigned char)c) ? (char)std::tolower((unsigned char)c) : ' ';
        for (size_t i = 0; i + 3 <= low.size(); i++) g.insert(low.substr(i, 3));
        return g;
    };
    const auto x = grams(a), y = grams(b);
    if (x.empty() || y.empty()) return 0;
    size_t common = 0;
    for (const auto& t : x) common += y.count(t);
    return (double)common / (double)(x.size() + y.size() - common);
}

std::string note(int turn, const std::string& what) { return "section " + std::to_string(turn) + ": " + what; }

}  // namespace

EvItem* Evergreen::find(const std::string& id) {
    const auto it = std::find_if(items_.begin(), items_.end(), [&](const EvItem& e) { return e.id == id; });
    return it == items_.end() ? nullptr : &*it;
}

bool Evergreen::add(const std::string& kind, const std::string& raw, const std::string& scope, int turn) {
    // The model copies the "(scope) " prefix of the listing into the text: it is shown once, from the field
    std::string text = raw;
    if (!scope.empty() && text.starts_with("(" + scope + ")")) text = trim(text.substr(scope.size() + 2));
    if (text.empty()) return false;
    std::string similar;
    double best = 0;
    for (const auto& e : items_) {
        if (!is_current(e) || e.kind != kind || e.scope != scope) continue;
        const double sim = trigram_similarity(e.text, text);
        if (sim > best) best = sim, similar = e.id;
    }
    if (best >= kDuplicate) return false;
    items_.push_back(
        {"E" + std::to_string(next_++), kind, text, scope, "current", "", turn, {note(turn, "created")}, ""});
    if (best >= kConflict) {  // the vector may have moved: look both entries up again
        EvItem* fresh = &items_.back();
        EvItem* other = find(similar);
        fresh->status = other->status = "conflict";
        fresh->link = other->id, other->link = fresh->id;
        fresh->history.push_back(note(turn, "possible conflict with " + other->id));
        other->history.push_back(note(turn, "possible conflict with " + fresh->id));
    }
    return true;
}

bool Evergreen::replace(const std::string& id, const std::string& text, const std::string& scope, int turn) {
    EvItem* old = find(id);
    if (!old || !is_current(*old) || text.empty()) return false;
    const std::string kind = old->kind, where = old->scope.empty() ? scope : old->scope;
    items_.push_back(
        {"E" + std::to_string(next_++), kind, text, where, "current", "", turn, {note(turn, "replaces " + id)}, ""});
    old = find(id);
    if (old->status == "conflict")  // the other side of the conflict is alone again
        if (EvItem* partner = find(old->link)) partner->status = "current", partner->link.clear();
    old->status = "superseded", old->link = items_.back().id;
    old->history.push_back(note(turn, "superseded by " + items_.back().id));
    return true;
}

int Evergreen::apply(const std::string& edits, const std::string& scope, int turn) {
    int n = 0;
    std::istringstream in(edits);
    for (std::string line; std::getline(in, line);) {
        line = trim(line);
        if (line.size() < 3 || (line[0] != '+' && line[0] != '~' && line[0] != '-')) continue;
        const std::string rest = trim(line.substr(1));
        std::string kind, text;
        if (line[0] == '-') {
            // "- E5" or "- E5: outdated, replaced by ...": the id ends at the first colon or blank
            EvItem* e = find(rest.substr(0, rest.find_first_of(": \t")));
            if (!e || !is_current(*e)) continue;
            e->status = "closed", e->history.push_back(note(turn, "closed"));
            n++;
        } else if (line[0] == '+' && parse_add(rest, kind, text)) {
            n += add(kind, clip(text, 400), scope, turn) ? 1 : 0;
        } else if (line[0] == '~' && rest.contains(':')) {
            const size_t colon = rest.find(':');
            n += replace(trim(rest.substr(0, colon)), clip(trim(rest.substr(colon + 1)), 400), scope, turn) ? 1 : 0;
        }
    }
    return n;
}

size_t Evergreen::current() const {
    return (size_t)std::count_if(items_.begin(), items_.end(), [&](const EvItem& e) { return is_current(e); });
}

std::string Evergreen::listing() const {
    std::string s;
    for (const auto& e : items_)
        if (is_current(e))
            s += e.id + " [" + e.kind + "] " + (e.scope.empty() ? "" : "(" + e.scope + ") ") + e.text + "\n";
    return s;
}

void Evergreen::set_items(std::vector<EvItem> items) {
    items_ = std::move(items);
    next_ = 1;
    for (const auto& e : items_)
        if (e.id.size() > 1 && std::isdigit((unsigned char)e.id[1]))
            next_ = std::max(next_, std::atoi(e.id.c_str() + 1) + 1);
}

const EvItem* Evergreen::replaced(const EvItem& e) const {
    const auto it = std::find_if(items_.begin(), items_.end(),
                                 [&](const EvItem& o) { return o.status == "superseded" && o.link == e.id; });
    return it == items_.end() ? nullptr : &*it;
}

std::string Evergreen::render() const {
    // Entries of one scope under one heading, scopes in the order of their first entry, entries without a scope first;
    // an entry that replaced another says what it replaced, so the reader knows which value is outdated
    std::vector<std::string> scopes{""};
    for (const auto& e : items_)
        if (is_current(e) && std::find(scopes.begin(), scopes.end(), e.scope) == scopes.end())
            scopes.push_back(e.scope);
    std::string s;
    for (const auto& scope : scopes) {
        std::string block;
        for (const char* kind : {"goal", "rule", "decision", "open"})
            for (const auto& e : items_) {
                if (e.kind != kind || !is_current(e) || e.scope != scope) continue;
                block += "- [" + e.kind + "] " + e.text;
                if (const EvItem* old = replaced(e)) block += " (replaces: " + clip(old->text, 80) + ")";
                if (e.status == "conflict")
                    block += " (possible conflict with " + e.link + ": ask the user which one holds)";
                block += '\n';
            }
        if (!block.empty()) s += (scope.empty() ? "" : "### " + scope + "\n") + block;
    }
    return s;
}

void Evergreen::enforce_cap(size_t max_chars) {
    while (render().size() > max_chars && !items_.empty()) {
        // Past a long history the oldest entry that is no longer in force goes first: it costs memory, not prompt
        const auto gone = std::find_if(items_.begin(), items_.end(), [&](const EvItem& e) { return !is_current(e); });
        if (items_.size() > 200 && gone != items_.end()) {
            items_.erase(gone);
            continue;
        }
        size_t victim = items_.size();
        for (size_t i = 0; i < items_.size(); i++)
            if (is_current(items_[i]) &&
                (victim == items_.size() || drop_rank(items_[i].kind) < drop_rank(items_[victim].kind)))
                victim = i;
        if (victim == items_.size()) break;
        items_[victim].status = "closed";
        items_[victim].history.emplace_back("dropped to fit the cap");
    }
}

}  // namespace tona::context
