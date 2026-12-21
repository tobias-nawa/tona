// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Models page: filter, the shared list (core/model_list.h) with groups, search and sort, and the model under the
// cursor as one detail line below the list, or as a pane beside it on a wide terminal
#include <algorithm>
#include <format>

#include "client/views/format.h"
#include "client/views/term.h"
#include "client/views/text.h"
#include "client/views/view.h"
#include "core/catalog.h"

namespace tona::client {

namespace {

namespace li = install::list;

// The list library clips a line at the width it gets and does not mark the cut: it gets a width nothing reaches and
// line_string cuts with an ellipsis
constexpr int kUncut = 1000;

std::string filter_line(const UiState& s) {
    const std::vector<std::string> languages = filter_languages(s);
    std::string task = tr("filter_all_tasks");
    if (s.filter.task > 0 && s.filter.task <= s.offer.tasks.size()) task = s.offer.tasks[s.filter.task - 1].label;
    const std::string language = s.filter.language > 0 && s.filter.language < languages.size()
                                     ? languages[s.filter.language]
                                     : tr("filter_any_language");
    const char* fits_key = s.offer.fits_by_class ? "filter_fits_mac" : "filter_fits";
    const std::string fits = s.filter.fits_only ? tr(fits_key) : tr("filter_all_sizes");
    const std::string head = " " + tr("filter_title") + " " + bold(task + " · " + language + " · " + fits) + "   ";
    const std::string keys = dim("f " + tr("k_filter") + "  t " + tr("k_language") + "  m " + tr("k_fits"));
    // The longest filter does not leave room for the words on 80 columns: the three keys alone then
    return top::width(head + keys) < s.width ? head + keys : head + dim("f t m");
}

// A line cut to `width` columns: the cell that does not fit ends in "…", never in the middle of a word without a mark
li::Line cut_line(li::Line line, int width) {
    int used = 0;
    for (size_t i = 0; i < line.cells.size(); i++) {
        li::Cell& c = line.cells[i];
        const int w = li::text_width(c.text);
        if (used + w <= width) {
            used += w;
            continue;
        }
        c.text = cell(c.text, std::max(1, width - used));
        line.cells.resize(i + 1);
        break;
    }
    return line;
}

// A line of the list as a string of `width` columns: the cells in their roles, the cursor row as one selected bar
std::string line_string(const li::Line& uncut, int width) {
    const li::Line line = cut_line(uncut, width);
    std::string text = li::text_of(line);
    text += std::string(static_cast<size_t>(std::max(0, width - li::text_width(text))), ' ');
    if (line.cursor) return paint_selected(text, width);
    std::string out;
    int used = 0;
    for (const li::Cell& c : line.cells) out += paint_role(c.role, c.text), used += li::text_width(c.text);
    return out + std::string(static_cast<size_t>(std::max(0, width - used)), ' ');
}

// The load progress of a switch on one line: the bar goes first when the line is too long, then the long form of the
// hint (the words say the same)
std::string switching_line(const UiState& s) {
    const ModelCard* to = s.offer.find(s.switching_to);
    const ModelCard* from = s.offer.find(s.switching_from);
    const std::string head = " " + fill(tr("switching_progress"), to ? to->name : s.switching_to,
                                        std::format("{:.0f}", 100 * s.server.load_fraction()));
    // Esc is only the way back when there is a model to go back to
    const std::string back = from ? from->name : s.switching_from;
    const bool has_back = !s.switching_from.empty();
    const std::string tails[] = {has_back ? fill(tr("switching_cancel"), back) : "",
                                 has_back ? fill(tr("switching_cancel_short"), back) : ""};
    for (const std::string& tail : tails)
        for (const int bar : {16, 8, 0}) {
            const std::string line = head + (bar ? " " + meter(s.server.load_fraction(), bar) : "") + "   " + dim(tail);
            if (top::width(line) <= s.width) return line;
        }
    return head + "   " + dim(cell(tails[1], std::max(8, s.width - top::width(head) - 3)));
}

// The last line: what Enter does, or the load progress of a switch
std::string action_line(const UiState& s, const ModelRow* row) {
    if (!s.switching_to.empty()) return switching_line(s);
    if (!s.local || !row || row->section != ModelRow::Section::Installed || row->loaded) return "";
    if (install::is_audio_model(row->card->id)) return " " + tr("enter_audio");
    if (install::is_document_model(row->card->id)) return " " + tr("enter_documents");
    const int n = (int)running_conversations(s).size();
    return " " + (n > 0 ? fill(tr("enter_switch_asks"), row->card->name, fnum(n))
                        : fill(tr("enter_switch"), row->card->name));
}

// The list with its scrollbar column; at a wide terminal the detail pane stands beside it
Lines list_block(const UiState& s, const li::ListInput& in, const li::ListView& v, int width) {
    Lines out{line_string(v.head, width)};
    for (const li::Line& line : v.rows)
        out.push_back(line_string(line, width - 2) + " " + paint_role(line.bar.role, line.bar.text));
    if (s.width < kModelsPaneFrom) return out;
    const int pane = s.width - width - 3;
    const std::vector<li::Line> detail = v.current ? li::detail(*v.current, in, pane) : std::vector<li::Line>{};
    for (size_t i = 0; i < out.size(); i++) {
        const bool has = i >= 1 && i - 1 < detail.size();
        out[i] += " " + dim("│") + " " + (has ? line_string(detail[i - 1], pane) : "");
    }
    return out;
}

}  // namespace

Lines view_models(const UiState& s, int rows_available) {
    const std::vector<ModelRow> rows = model_rows(s);
    const li::ListInput in = model_list_input(s, rows);
    li::ListState st = s.list;  // the page draws from a copy: the scroll is kept by the keys
    const int width = models_list_width(s);
    const li::ListView v = li::layout(in, st, width, models_list_rows(s));
    const ModelRow* row = v.current ? &rows[static_cast<size_t>(v.current - in.items.data())] : nullptr;
    Lines out{filter_line(s)};
    for (std::string& l : list_block(s, in, v, width)) out.push_back(std::move(l));
    if (s.width < kModelsPaneFrom) {
        out.push_back(rule_line(s.width));
        if (v.current) {
            for (const li::Line& l : li::detail_strip(*v.current, kUncut)) out.push_back(line_string(l, s.width));
        } else {
            out.emplace_back();
            out.emplace_back();
        }
    }
    out.resize(static_cast<size_t>(rows_available - 1));
    out.push_back(action_line(s, row));
    return out;
}

}  // namespace tona::client
