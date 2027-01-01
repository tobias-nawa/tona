// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The cells of the model list: rows in fixed columns, group headers, the search line, the scrollbar and the detail
// pane. Only the rows inside the window are formatted.
#include <algorithm>
#include <cmath>
#include <format>

#include "core/ui/model_list.h"

namespace tona::install::list {

int text_width(const std::string& s) {
    int n = 0;
    for (const char c : s)
        if ((static_cast<unsigned char>(c) & 0xC0) != 0x80) n++;
    return n;
}

namespace {

// The first `width` characters of `s`
std::string head_of(const std::string& s, int width) {
    std::string out;
    int n = 0;
    for (const char c : s) {
        if ((static_cast<unsigned char>(c) & 0xC0) != 0x80 && n++ == width) break;
        out += c;
    }
    return out;
}

}  // namespace

std::string pad(const std::string& s, int width) {
    const int w = text_width(s);
    if (w <= width) return s + std::string(static_cast<size_t>(width - w), ' ');
    return head_of(s, std::max(0, width - 1)) + "…";
}

std::string pad_left(const std::string& s, int width) {
    const int w = text_width(s);
    return w >= width ? pad(s, width) : std::string(static_cast<size_t>(width - w), ' ') + s;
}

std::string purpose_brief(const std::string& id) {
    static const std::pair<const char*, const char*> words[] = {{"coding", "code"},    {"knowledge", "know"},
                                                                {"documents", "docs"}, {"transcription", "audio"},
                                                                {"vision", "see"},     {"images", "img"}};
    for (const auto& [key, word] : words)
        if (id == key) return word;
    return id;
}

std::string purpose_chip(const std::string& id) {
    static const std::pair<const char*, const char*> words[] = {{"coding", "Coding"},       {"knowledge", "Knowledge"},
                                                                {"documents", "Documents"}, {"transcription", "Audio"},
                                                                {"speech", "Speech"},       {"images", "Images"}};
    for (const auto& [key, word] : words)
        if (id == key) return word;
    return id;
}

std::string text_of(const Line& line) {
    std::string s;
    for (const Cell& c : line.cells) s += c.text;
    return s;
}

namespace {

struct FitText {
    const char *mark, *word, *long_text;
    Role role;
};

FitText fit_text(Fit f) {
    switch (f) {
        case Fit::Vram:
            return {"✓", "fits", "all in graphics memory", Role::Ok};
        case Fit::Ram:
            return {"✓", "+RAM", "experts stream from RAM", Role::Ok};
        case Fit::Tight:
            return {"~", "tight", "tight, little room for context", Role::Tight};
        case Fit::TooLarge:
            break;
    }
    return {"✗", "too big", "does not fit", Role::Bad};
}

// One decimal, as every size on a screen (decimal GB)
std::string size_text(double gb) { return std::format("{:.1f} GB", gb); }

Cell rank_cell(const Item& m, const std::vector<Purpose>& purposes) {
    const Rank r = rank_of(m, purposes);
    if (r == Rank::Recommended) return {"★ ", Role::Star};
    if (r == Rank::Alternative) return {"◆ ", Role::Accent};
    if (m.status != Status::Offered) return {"○ ", Role::New};
    return {"  ", Role::Plain};
}

std::string briefs(const Item& m, const std::vector<Purpose>& purposes) {
    std::string out;
    for (const std::string& id : m.purposes) {
        std::string word = purpose_brief(id);
        for (const Purpose& p : purposes)
            if (p.id == id && !p.brief.empty()) word = p.brief;
        out += (out.empty() ? "" : ",") + word;
    }
    return out;
}

// Cuts the cells so that the line is at most `width` columns
void clip(Line& line, int width) {
    int used = 0;
    for (size_t i = 0; i < line.cells.size(); i++) {
        const int w = text_width(line.cells[i].text);
        if (used + w > width) {
            line.cells[i].text = head_of(line.cells[i].text, std::max(0, width - used));
            line.cells.resize(i + 1);
            return;
        }
        used += w;
    }
}

Cell speed_cell(const Item& m, Role base) {
    if (m.speed_text.empty()) return {pad("–", 14), Role::Dim};
    return {pad(m.speed_text, 14), base};
}

// What follows the fit column: the licence, the word "new" or the state, the issue
void tail_cells(Line& line, const Item& m, int inner) {
    const std::string word = m.state.empty() && m.is_new ? "new" : m.state;
    line.cells.push_back({pad(word, 9), m.state.empty() ? Role::New : Role::Dim});
    if (inner < 100) return;
    line.cells.push_back({pad(m.license, 13), Role::Dim});
    line.cells.push_back({m.issue, Role::Dim});
}

Line item_line(const Item& m, const ListInput& in, bool cursor, int inner) {
    const bool wide = inner >= 84;
    const Group g = group_of(m, in.purposes);
    const Role base = g >= Group::OtherPurposes ? Role::Dim : Role::Plain;
    const FitText f = fit_text(m.fit);
    Line line;
    line.cursor = cursor;
    line.cells = {{cursor ? "▌" : " ", Role::Accent},
                  {in.boxes ? (m.marked ? "[x] " : "[ ] ") : "  ", base},
                  rank_cell(m, in.purposes),
                  {pad(m.name, wide ? 22 : 16), cursor ? Role::Title : base},
                  {pad(briefs(m, in.purposes), wide ? 12 : 9), Role::Dim},
                  {pad_left(m.size_gb > 0 ? size_text(m.size_gb) : "", 8) + "  ", base},
                  speed_cell(m, base),
                  {m.size_gb > 0 ? std::string(f.mark) + " " + pad(f.word, 8) : std::string(10, ' '),
                   g == Group::TooLarge ? Role::Bad : f.role}};
    tail_cells(line, m, inner);
    clip(line, inner);
    return line;
}

Line header_line(Group g, int count, int inner) {
    const std::string label = std::format("{} · {}", group_label(g), count);
    const int rest = std::max(0, inner - 4 - text_width(label) - 1);
    std::string tail = " ";
    for (int i = 0; i < rest; i++) tail += "─";
    return {{{"── ", Role::Dim}, {label, Role::Title}, {tail, Role::Dim}}, false, {}};
}

// One entry of the list before it is formatted: a header, hairline separator, or a model
struct Entry {
    enum class Kind { Item, GroupHeader, ColHeader, Hairline } kind = Kind::Item;
    int item = -1;
    Group group = Group::Recommended;
    int count = 0;
};

// The state column of a list without boxes holds "loading 100%" while a model loads
constexpr int kLoadingStatusWidth = 11;

int calm_name_width(int inner) { return std::clamp(inner - 53, 16, 25); }

Line calm_col_header(const ListInput& in, int inner) {
    const int nw = calm_name_width(inner);
    const std::string prefix = in.boxes ? "     " : "   ";
    const int status_w = in.boxes ? 9 : kLoadingStatusWidth;
    Line line;
    line.cells = {{prefix + pad("Model", nw), Role::Dim},
                  {pad("Quality", 14), Role::Dim},
                  {pad_left(in.speed_col, 13) + "  ", Role::Dim},
                  {pad_left("Size", 8) + "  ", Role::Dim},
                  {pad_left(in.status_col, status_w), Role::Dim}};
    clip(line, inner);
    return line;
}

// The rule between the recommended models and the others; a label (`ListInput::divider_label`) sits in it
Line hairline_row(const ListInput& in, int inner) {
    std::string bar = " ";
    if (!in.divider_label.empty()) bar += "── " + in.divider_label + " ";
    while (text_width(bar) < inner - 1) bar += "─";
    return {{{bar, Role::Dim}}, false, {}};
}

void push_quality_cells(Line& line, const Item& m, bool unfit) {
    const int bars = std::clamp(m.quality_bars, 0, 5);
    std::string fill, empty;
    for (int i = 0; i < bars; i++) fill += "█";
    for (int i = bars; i < 5; i++) empty += "░";
    const Role fill_role = (!unfit && bars >= 4) ? Role::Accent : Role::Dim;
    line.cells.push_back({fill, fill_role});
    line.cells.push_back({empty + " ", Role::Dim});
    const std::string q = m.quality_text.empty() ? "open" : m.quality_text;
    line.cells.push_back({pad(q, 8), unfit ? Role::Dim : Role::Plain});
}

Cell calm_prefix_cell(const Item& m, const ListInput& in, bool unfit, bool cursor) {
    if (in.boxes) {
        const std::string box = unfit ? "  —  " : (m.marked ? " [x] " : " [ ] ");
        return {box, (!unfit && m.marked) ? Role::Accent : Role::Dim};
    }
    // The cursor has a mark of its own, so it shows without color; the model that runs says "active" in its state
    return {cursor ? " ▸ " : "   ", cursor ? Role::Accent : Role::Plain};
}

Cell calm_tail_cell(const Item& m, const ListInput& in) {
    const bool active = !in.boxes && m.state == "running";
    const std::string tail = active ? "active" : !in.boxes && !m.state.empty() ? m.state : briefs(m, in.purposes);
    return {pad_left(tail, in.boxes ? 9 : kLoadingStatusWidth), active ? Role::Accent : Role::Dim};
}

Line calm_item_line(const Item& m, const ListInput& in, bool cursor, int inner) {
    const bool unfit = m.fit == Fit::TooLarge;
    const Role base = unfit ? Role::Dim : Role::Plain;
    Line line;
    line.cursor = cursor;
    line.cells.push_back(calm_prefix_cell(m, in, unfit, cursor));
    line.cells.push_back({pad(m.name, calm_name_width(inner)), cursor ? Role::Title : base});
    push_quality_cells(line, m, unfit);
    const std::string pc = unfit && !m.unfit_text.empty() ? m.unfit_text : m.speed_text.empty() ? "–" : m.speed_text;
    line.cells.push_back({pad_left(pc, 13) + "  ", unfit || m.speed_text.empty() ? Role::Dim : base});
    line.cells.push_back({pad_left(m.size_gb > 0 ? size_text(m.size_gb) : "", 8) + "  ", base});
    line.cells.push_back(calm_tail_cell(m, in));
    clip(line, inner);
    return line;
}

std::vector<Entry> calm_entries_of(const ListInput& in, const std::vector<int>& shown) {
    std::vector<Entry> out;
    if (shown.empty()) return out;
    out.push_back({Entry::Kind::ColHeader, -1, Group::Recommended, 0});
    bool saw_top = false, drew_sep = false;
    for (const int i : shown) {
        const Item& m = in.items[i];
        const bool top = in.group_installed ? (m.active || m.installed)
                                            : (m.fit != Fit::TooLarge && rank_of(m, in.purposes) == Rank::Recommended);
        if (top) {
            saw_top = true;
        } else if ((saw_top || in.group_installed) && !drew_sep) {
            out.push_back({Entry::Kind::Hairline, -1, Group::AlsoFits, 0});
            drew_sep = true;
        }
        out.push_back({Entry::Kind::Item, i, Group::Recommended, 0});
    }
    return out;
}

std::vector<Entry> entries_of(const ListInput& in, const std::vector<int>& shown) {
    if (in.calm) return calm_entries_of(in, shown);
    std::vector<Entry> out;
    int counts[kGroups] = {};
    for (const int i : shown) counts[static_cast<int>(group_of(in.items[i], in.purposes))]++;
    int last = -1;
    for (const int i : shown) {
        const Group g = group_of(in.items[i], in.purposes);
        if (static_cast<int>(g) != last)
            out.push_back({Entry::Kind::GroupHeader, -1, g, counts[static_cast<int>(g)]}), last = static_cast<int>(g);
        out.push_back({Entry::Kind::Item, i, g, 0});
    }
    return out;
}

// Keeps the cursor row and the header above it in the window; returns the first row of the window
int window_start(int scroll, int cursor_row, int total, int rows) {
    if (cursor_row >= 0) {
        if (cursor_row < scroll + 1) scroll = std::max(0, cursor_row - 1);
        if (cursor_row >= scroll + rows) scroll = cursor_row - rows + 1;
    }
    return std::clamp(scroll, 0, std::max(0, total - rows));
}

Cell bar_cell(int row, int total, int rows, int scroll) {
    if (total <= rows) return {" ", Role::Plain};
    const int thumb = std::max(1, static_cast<int>(std::lround(rows * static_cast<double>(rows) / total)));
    const int top = static_cast<int>(std::lround(static_cast<double>(scroll) / (total - rows) * (rows - thumb)));
    return row >= top && row < top + thumb ? Cell{"┃", Role::Accent} : Cell{"│", Role::Dim};
}

Line head_line(const ListState& st, const ListView& v, int width) {
    const std::string search = st.typing ? "/ " + st.query + "▏" : st.query.empty() ? "/ search" : "/ " + st.query;
    const std::string pos = v.position > 0 ? std::format("{} of {}", v.position, v.count) : "0 of 0";
    const std::string sort = std::string(sort_label(st.sort)) + (st.hide_big ? " ▼ · hide big" : " ▼");
    const std::string left = pad(search, 22);
    const int gap = std::max(1, width - 1 - text_width(left) - 5 - text_width(sort) - text_width(pos) - 1);
    Line line;
    line.cells = {{" " + left, st.typing || !st.query.empty() ? Role::Accent : Role::Dim},
                  {"sort ", Role::Dim},
                  {sort, Role::Accent},
                  {std::string(static_cast<size_t>(gap), ' '), Role::Plain},
                  {pos, Role::Dim}};
    clip(line, width);
    return line;
}

Line render_entry(const Entry& en, const ListInput& in, bool cursor, int inner) {
    if (en.kind == Entry::Kind::GroupHeader) return header_line(en.group, en.count, inner);
    if (en.kind == Entry::Kind::ColHeader) return calm_col_header(in, inner);
    if (en.kind == Entry::Kind::Hairline) return hairline_row(in, inner);
    return in.calm ? calm_item_line(in.items[en.item], in, cursor, inner)
                   : item_line(in.items[en.item], in, cursor, inner);
}

}  // namespace

ListView layout(const ListInput& in, ListState& st, int width, int rows) {
    ListView v;
    const std::vector<int> shown = order(in, st);
    v.count = static_cast<int>(shown.size());
    int at = -1;
    for (size_t i = 0; i < shown.size() && at < 0; i++)
        if (in.items[shown[i]].id == st.cursor_id) at = static_cast<int>(i);
    if (at < 0 && !shown.empty()) at = 0, st.cursor_id = in.items[shown[0]].id;
    v.position = at + 1;
    if (at >= 0) v.current = &in.items[shown[static_cast<size_t>(at)]];
    const std::vector<Entry> entries = entries_of(in, shown);
    int cursor_row = -1;
    for (size_t i = 0; i < entries.size(); i++)
        if (entries[i].item >= 0 && in.items[entries[i].item].id == st.cursor_id) cursor_row = static_cast<int>(i);
    const int total = static_cast<int>(entries.size());
    st.rows = rows;
    st.scroll = window_start(st.scroll, cursor_row, total, rows);
    const int inner = width - 2;
    for (int r = 0; r < rows; r++) {
        const size_t e = static_cast<size_t>(st.scroll) + static_cast<size_t>(r);
        Line line;
        if (e < entries.size()) {
            line = render_entry(entries[e], in, static_cast<int>(e) == cursor_row, inner);
        } else if (r == 0) {
            const std::string msg =
                st.query.empty() ? "No models." : "No model matches “" + st.query + "”. Esc clears the search.";
            line.cells = {{"  " + msg, Role::Tight}};
        }
        line.bar = bar_cell(r, total, rows, st.scroll);
        v.rows.push_back(std::move(line));
    }
    v.head = head_line(st, v, width);
    return v;
}

namespace {

std::string label_of(const ListInput& in, const std::string& id) {
    for (const Purpose& p : in.purposes)
        if (p.id == id) return p.label;
    return id;
}

std::string verdict_text(const Item& m, const ListInput& in) {
    const auto first = [&](const std::vector<std::string>& ids) {
        for (const Purpose& p : in.purposes)
            if (p.on && std::find(ids.begin(), ids.end(), p.id) != ids.end()) return label_of(in, p.id);
        return label_of(in, ids.front());
    };
    if (!m.recommended_for.empty()) return "Recommended for " + first(m.recommended_for);
    if (!m.alternative_for.empty()) return "Alternative for " + first(m.alternative_for);
    const std::string issue = m.issue.empty() ? "" : " (" + m.issue + ")";
    if (m.status == Status::Candidate) return "Being built into Tona" + issue;
    if (m.status == Status::Coming) return "Coming" + issue;
    return "Available";
}

constexpr int kLabel = 10;  // columns of the label of a fact: "Weaker at" and a space

// The label column: wide enough for the longest label and a space ("Still open" is 10 characters and needs 11)
int label_column(const std::vector<Fact>& facts) {
    int w = kLabel;
    for (const Fact& f : facts) w = std::max(w, text_width(f.label) + 1);
    return std::max(w, text_width("License") + 1);
}

// The value wrapped at spaces under its label: a long license or a list of languages is never cut
void fact_lines(std::vector<Line>& out, const std::string& label, const Cell& value, int width, int label_w) {
    const int room = std::max(8, width - label_w);
    std::string rest = value.text;
    bool first = true;
    do {
        std::string part = rest;
        if (text_width(part) > room) {
            const std::string head = head_of(part, room);
            const size_t sp = head.rfind(' ');
            part = sp == std::string::npos || sp == 0 ? head : head.substr(0, sp);
        }
        rest = rest.substr(part.size());
        while (rest.starts_with(' ')) rest.erase(0, 1);
        Line line;
        line.cells = {{pad(first ? label : "", label_w), Role::Dim}, {part, value.role}};
        out.push_back(std::move(line));
        first = false;
    } while (!rest.empty());
}

}  // namespace

const char* fit_words(Fit f) { return fit_text(f).long_text; }

std::vector<Line> detail(const Item& m, const ListInput& in, int width) {
    const FitText f = fit_text(m.fit);
    const bool pick = rank_of(m, in.purposes) != Rank::None || !m.recommended_for.empty();
    std::vector<Line> out;
    out.push_back({{{m.name, Role::Title}}, false, {}});
    out.push_back({{{verdict_text(m, in), pick ? Role::Star : Role::New}}, false, {}});
    out.push_back({});
    const int label_w = label_column(m.facts);
    for (const Fact& fact : m.facts) fact_lines(out, fact.label, {fact.value, fact.role}, width, label_w);
    if (m.size_gb > 0) {
        fact_lines(out, "Fit", {std::string(f.mark) + " " + f.long_text, f.role}, width, label_w);
        if (!in.machine.empty()) fact_lines(out, "", {"on " + in.machine, Role::Dim}, width, label_w);
        fact_lines(out, "Size", {size_text(m.size_gb), Role::Plain}, width, label_w);
    }
    if (!m.license.empty()) fact_lines(out, "License", {m.license, Role::Plain}, width, label_w);
    return out;
}

Line detail_line(const Item& m, int width) {
    const FitText f = fit_text(m.fit);
    Line line;
    line.cells = {{" " + m.name + "  ", Role::Title},
                  {m.size_gb > 0 ? std::string(f.mark) + " " + f.word : "", f.role},
                  {m.why.empty() ? "" : "  " + m.why, Role::Plain}};
    clip(line, width);
    return line;
}

std::vector<Line> detail_strip(const Item& m, int width) {
    Line l1;
    l1.cells = {{" " + m.name, Role::Title}};
    const std::string& summary = m.detail_summary.empty() ? m.why : m.detail_summary;
    if (!summary.empty()) l1.cells.push_back({"  " + summary, Role::Dim});
    clip(l1, width);
    Line l2;
    if (!m.detail_note.empty()) l2.cells = {{" " + m.detail_note, Role::Dim}};
    clip(l2, width);
    return {std::move(l1), std::move(l2)};
}

}  // namespace tona::install::list
