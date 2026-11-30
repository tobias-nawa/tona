#include "context/evergreen.h"

#include <algorithm>
#include <sstream>

namespace tona::context {

namespace {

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

}  // namespace

namespace {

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

}  // namespace

int Evergreen::apply(const std::string& edits) {
    int n = 0;
    std::istringstream in(edits);
    for (std::string line; std::getline(in, line);) {
        line = trim(line);
        if (line.size() < 3 || (line[0] != '+' && line[0] != '~' && line[0] != '-')) continue;
        const std::string rest = trim(line.substr(1));
        if (line[0] == '-') {
            const auto it = std::find_if(items_.begin(), items_.end(), [&](const EvItem& e) { return e.id == rest; });
            if (it == items_.end()) continue;
            items_.erase(it);
            n++;
            continue;
        }
        std::string kind, text;
        if (line[0] == '+' && parse_add(rest, kind, text)) {
            items_.push_back({"E" + std::to_string(next_++), kind, clip(text, 400)});
            n++;
            continue;
        }
        const size_t colon = rest.find(':');
        if (line[0] != '~' || colon == std::string::npos) continue;
        const std::string head = trim(rest.substr(0, colon));
        const auto it = std::find_if(items_.begin(), items_.end(), [&](const EvItem& e) { return e.id == head; });
        if (it != items_.end() && !trim(rest.substr(colon + 1)).empty())
            it->text = clip(trim(rest.substr(colon + 1)), 400), n++;
    }
    return n;
}

std::string Evergreen::listing() const {
    std::string s;
    for (const auto& e : items_) s += e.id + " [" + e.kind + "] " + e.text + "\n";
    return s;
}

std::string Evergreen::render() const {
    std::string s;
    for (const char* kind : {"goal", "rule", "decision", "open"})
        for (const auto& e : items_)
            if (e.kind == kind) s += "- [" + e.kind + "] " + e.text + "\n";
    return s;
}

void Evergreen::enforce_cap(size_t max_chars) {
    while (render().size() > max_chars && !items_.empty()) {
        size_t victim = 0;
        for (size_t i = 1; i < items_.size(); i++)
            if (drop_rank(items_[i].kind) < drop_rank(items_[victim].kind)) victim = i;
        items_.erase(items_.begin() + (ptrdiff_t)victim);
    }
}

}  // namespace tona::context
