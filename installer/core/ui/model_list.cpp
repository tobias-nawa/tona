// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/ui/model_list.h"

#include <algorithm>
#include <cctype>

namespace tona::install::list {

namespace {

bool has_id(const std::vector<std::string>& v, const std::string& id) {
    return std::find(v.begin(), v.end(), id) != v.end();
}

bool chosen(const std::vector<Purpose>& purposes, const std::string& id) {
    return std::any_of(purposes.begin(), purposes.end(), [&](const Purpose& p) { return p.on && p.id == id; });
}

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

double fit_weight(Fit f) {
    switch (f) {
        case Fit::Vram:
            return 1.0;
        case Fit::Ram:
            return 0.9;
        case Fit::Tight:
            return 0.6;
        case Fit::TooLarge:
            return 0.0;
    }
    return 0.0;
}

double verdict_weight(const Item& m, Rank r) {
    if (r == Rank::Recommended) return 1.0;
    if (r == Rank::Alternative) return 0.9;
    switch (m.status) {
        case Status::Offered:
            return 0.8;
        case Status::Candidate:
            return 0.7;
        case Status::Coming:
            return 0.5;
    }
    return 0.5;
}

bool less_by(Sort sort, const Item& a, const Item& b, const std::vector<Purpose>& purposes) {
    switch (sort) {
        case Sort::Recommended: {
            const double sa = score(a, purposes), sb = score(b, purposes);
            if (sa != sb) return sa > sb;
            if (a.added != b.added) return a.added < b.added;
            break;
        }
        case Sort::Size:
            if (a.size_gb != b.size_gb) return a.size_gb < b.size_gb;
            break;
        case Sort::Speed:
            if (a.speed != b.speed) return a.speed > b.speed;
            break;
        case Sort::Newest:
            if (a.added != b.added) return a.added > b.added;
            break;
        case Sort::Name:
            break;
    }
    const std::string na = lower(a.name), nb = lower(b.name);
    return na != nb ? na < nb : a.id < b.id;
}

}  // namespace

Fit fit_for(double size_gb, double ram_gb, double vram_gb, bool one_memory, bool offered) {
    if (ram_gb <= 0 && !one_memory) return Fit::Ram;
    if (one_memory && size_gb > vram_gb && ram_gb >= 60.0 && size_gb <= ram_gb + 2.0) return Fit::Tight;
    const double room = one_memory ? vram_gb : ram_gb + vram_gb - 8;
    if (size_gb > room) return offered ? Fit::Tight : Fit::TooLarge;
    if (size_gb > room - 4) return Fit::Tight;
    return size_gb <= 0.9 * vram_gb ? Fit::Vram : Fit::Ram;
}

bool for_chosen_purpose(const Item& m, const std::vector<Purpose>& purposes) {
    return std::any_of(m.purposes.begin(), m.purposes.end(), [&](const std::string& p) { return chosen(purposes, p); });
}

Rank rank_of(const Item& m, const std::vector<Purpose>& purposes) {
    Rank best = Rank::None;
    for (const Purpose& p : purposes) {
        if (!p.on) continue;
        if (has_id(m.recommended_for, p.id)) return Rank::Recommended;
        if (has_id(m.alternative_for, p.id)) best = Rank::Alternative;
    }
    return best;
}

double score(const Item& m, const std::vector<Purpose>& purposes) {
    const double purpose = for_chosen_purpose(m, purposes) ? 1.0 : 0.3;
    return purpose * fit_weight(m.fit) * verdict_weight(m, rank_of(m, purposes));
}

Group group_of(const Item& m, const std::vector<Purpose>& purposes) {
    if (m.fit == Fit::TooLarge) return Group::TooLarge;
    if (!for_chosen_purpose(m, purposes)) return Group::OtherPurposes;
    if (rank_of(m, purposes) != Rank::None) return Group::Recommended;
    return m.status == Status::Offered ? Group::AlsoFits : Group::Coming;
}

const char* group_label(Group g) {
    static const char* const labels[kGroups] = {"Recommended for you", "Also fits", "Coming to Tona", "Other purposes",
                                                "Too large for this machine"};
    return labels[static_cast<int>(g)];
}

const char* sort_label(Sort s) {
    static const char* const labels[kSorts] = {"recommended", "size", "speed", "newest", "name"};
    return labels[static_cast<int>(s)];
}

bool matches(const Item& m, const std::string& query) {
    std::string hay = lower(m.name + " " + m.id + " " + m.license);
    for (const std::string& p : m.purposes) hay += " " + lower(p);
    const std::string q = lower(query);
    size_t from = 0;
    while (from < q.size()) {
        const size_t sp = q.find(' ', from);
        const std::string token = q.substr(from, sp == std::string::npos ? std::string::npos : sp - from);
        if (!token.empty() && !hay.contains(token)) return false;
        if (sp == std::string::npos) break;
        from = sp + 1;
    }
    return true;
}

namespace {

int calm_tier(const Item& m, const ListInput& in) {
    if (in.group_installed) {
        if (m.active) return 0;
        if (m.installed) return 1;
        return m.fit == Fit::TooLarge ? 3 : 2;
    }
    if (m.fit == Fit::TooLarge) return 2;
    return rank_of(m, in.purposes) == Rank::Recommended ? 0 : 1;
}

}  // namespace

std::vector<int> order(const ListInput& in, const ListState& st) {
    std::vector<int> shown;
    for (size_t i = 0; i < in.items.size(); i++) {
        const Item& m = in.items[i];
        if (st.hide_big && m.fit == Fit::TooLarge) continue;
        if (matches(m, st.query)) shown.push_back(static_cast<int>(i));
    }
    std::stable_sort(shown.begin(), shown.end(), [&](int a, int b) {
        if (in.calm) {
            const int ta = calm_tier(in.items[a], in), tb = calm_tier(in.items[b], in);
            if (ta != tb) return ta < tb;
            return less_by(st.sort, in.items[a], in.items[b], in.purposes);
        }
        const Group ga = group_of(in.items[a], in.purposes), gb = group_of(in.items[b], in.purposes);
        if (ga != gb) return ga < gb;
        return less_by(st.sort, in.items[a], in.items[b], in.purposes);
    });
    return shown;
}

namespace {

int index_of(const ListInput& in, const std::vector<int>& shown, const std::string& id) {
    for (size_t i = 0; i < shown.size(); i++)
        if (in.items[shown[i]].id == id) return static_cast<int>(i);
    return -1;
}

void move_cursor(const ListInput& in, ListState& st, int delta, bool absolute) {
    const std::vector<int> shown = order(in, st);
    if (shown.empty()) return;
    const int at = std::max(0, index_of(in, shown, st.cursor_id));
    const int to = absolute ? (delta < 0 ? 0 : static_cast<int>(shown.size()) - 1) : at + delta;
    st.cursor_id = in.items[shown[static_cast<size_t>(std::clamp(to, 0, static_cast<int>(shown.size()) - 1))]].id;
}

bool type_key(ListState& st, const Input& key) {
    switch (key.code) {
        case Input::Esc:
            return st.typing = false, st.query.clear(), true;
        case Input::Enter:
            return st.typing = false, true;
        case Input::Backspace:
            if (!st.query.empty()) {
                // one UTF-8 character: drop the continuation bytes and the lead byte
                while (!st.query.empty() && (static_cast<unsigned char>(st.query.back()) & 0xC0) == 0x80)
                    st.query.pop_back();
                if (!st.query.empty()) st.query.pop_back();
            }
            return true;
        case Input::Text:
            return st.query += key.text, true;
        default:
            return false;
    }
}

bool command_key(const ListInput& in, ListState& st, const Input& key) {
    const std::string& t = key.text;
    if (key.code == Input::Esc) {
        if (st.query.empty()) return false;
        return st.query.clear(), true;
    }
    if (key.code != Input::Text) return false;
    if (t == "k") return move_cursor(in, st, -1, false), true;
    if (t == "j") return move_cursor(in, st, 1, false), true;
    if (t == "/") return st.typing = true, true;
    if (t == "s") return st.sort = static_cast<Sort>((static_cast<int>(st.sort) + 1) % kSorts), true;
    if (t == "h") return st.hide_big = !st.hide_big, true;
    return false;
}

}  // namespace

bool handle_key(const ListInput& in, ListState& st, const Input& key) {
    const int page = std::max(1, st.rows - 2);
    switch (key.code) {
        case Input::Up:
            return move_cursor(in, st, -1, false), true;
        case Input::Down:
            return move_cursor(in, st, 1, false), true;
        case Input::PageUp:
            return move_cursor(in, st, -page, false), true;
        case Input::PageDown:
            return move_cursor(in, st, page, false), true;
        case Input::Home:
            return move_cursor(in, st, -1, true), true;
        case Input::End:
            return move_cursor(in, st, 1, true), true;
        default:
            break;
    }
    return st.typing ? type_key(st, key) : command_key(in, st, key);
}

}  // namespace tona::install::list
