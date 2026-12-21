// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The pages that replace the Start page in special states: server not running, first start with nothing installed;
// and the help page and the "terminal too small" page
#include <algorithm>
#include <format>

#include "client/server_log.h"
#include "client/views/format.h"
#include "client/views/term.h"
#include "client/views/text.h"
#include "client/views/view.h"

namespace tona::client {

namespace {

std::string option_row(const UiState& s, int index, const std::string& text, const std::string& note = "") {
    const bool on = s.start_cursor == index;
    if (on) return " " + paint_selected("▸ " + text + (note.empty() ? "" : "    " + note), 78);
    return "   " + text + (note.empty() ? "" : "    " + dim(note));
}

// One line when the finding and its fix fit; else the finding, and the fix on a line below (a fix cut off is no fix)
Lines check_rows(const UiState& s, const Check& c) {
    const std::string state = c.ok ? paint_ok(tr("check_ok")) : paint_warn(tr("check_warn"));
    const std::string head = "   " + cell(tr("check_" + c.name), 16) + " " + top::fit(state, 6);
    const int room = s.width - 1 - top::width(head);
    // The failed start is named in full in the log; here it is the same short text as the line above
    const std::string detail = c.name == "last_start" && !c.ok ? shorten_error(c.detail, 2 * room - 10) : c.detail;
    const std::string fix = !c.ok && !c.fix.empty() ? "→ " + c.fix : "";
    if (fix.empty() || top::width(detail) + 2 + top::width(fix) <= room)
        return {head + (detail.size() <= (size_t)room ? detail : cell(detail, room)) +
                (fix.empty() ? "" : "  " + dim(fix))};
    Lines out;
    const std::string indent((size_t)top::width(head), ' ');
    const Lines detail_rows = wrap_lines(detail, room);
    out.push_back(head + detail_rows.front());
    for (size_t i = 1; i < detail_rows.size(); i++) out.push_back(indent + detail_rows[i]);
    for (const std::string& l : wrap_lines(fix, room)) out.push_back(indent + dim(l));
    return out;
}

bool shares_task(const ModelCard& a, const ModelCard& b) {
    return std::ranges::any_of(a.tasks,
                               [&](const std::string& t) { return std::ranges::find(b.tasks, t) != b.tasks.end(); });
}

// The smallest model for the same work: a speech model is not a quicker way to the coding model
const ModelCard* smaller_card(const UiState& s, const ModelCard& than) {
    const ModelCard* best = nullptr;
    for (const ModelCard& c : s.offer.cards)
        if (!c.coming && c.id != than.id && shares_task(c, than) && c.size_gb > 0 && c.size_gb < than.size_gb &&
            (!best || c.size_gb < best->size_gb))
            best = &c;
    return best;
}

// The rows of down_actions: the first starts on the configured port (after a failed start it is "Try again"); another
// port is listed only while the configured one is taken
void down_options(const UiState& s, Lines& out) {
    const bool failed = !last_start_error(s).empty();
    int index = 0;
    for (const ActionKind kind : down_actions(s)) {
        std::string text = tr("down_log");
        if (kind == ActionKind::StartServer)
            text = failed ? tr("down_try_again") : fill(tr("down_retry"), std::to_string(s.config.s.port));
        if (kind == ActionKind::StartOnFreePort) text = fill(tr("down_free_port"), std::to_string(s.free_port));
        out.push_back(option_row(s, index++, text));
    }
}

// What the port row does, before Enter: the setting changes, and so does the address the agents use
Lines free_port_hint(const UiState& s) {
    Lines out;
    const auto rows = down_actions(s);
    if (std::ranges::find(rows, ActionKind::StartOnFreePort) == rows.end()) return out;
    const std::string was = std::to_string(s.config.s.port), now = std::to_string(s.free_port);
    // Two short lines: a wrapped sentence would break at another word on every width
    out.push_back(" " + dim(fill(tr("down_free_port_hint"), was, now)));
    out.push_back(" " + dim(fill(tr("down_free_port_hint_2"), now)));
    return out;
}

// The row of the last failed start: the error line without its prefix and paths, at most two screen lines
Lines failure_rows(const UiState& s) {
    const std::string why = last_start_error(s);
    if (why.empty()) return {};
    const int w = s.width - 3;
    int budget = 2 * w - top::width(fill(tr("down_last_error"), ""));
    Lines rows;
    // Wrapping at words wastes some columns, so a text that still needs three lines is cut shorter
    do {
        rows = wrap_lines(fill(tr("down_last_error"), shorten_error(why, budget)), w);
        budget -= 6;
    } while (rows.size() > 2 && budget > 20);
    if (rows.size() > 2) rows.resize(2);
    for (std::string& l : rows) l = " " + paint_bad(l);
    return rows;
}

// The log view of the down page: the title and the failure stay, the checks only when the log keeps a few lines too,
// and the log gets the rest, newest line at the bottom
Lines down_log_view(const UiState& s, Lines top_rows, Lines found, int rows) {
    constexpr int kMinLogLines = 6;
    const int wanted = 1 + std::min((int)s.log.size(), kMinLogLines);
    if ((int)(top_rows.size() + found.size()) + wanted <= rows)
        top_rows.insert(top_rows.end(), found.begin(), found.end());
    top_rows.push_back(section_row(log_title(s)));
    const Lines tail = log_tail_rows(s.log, rows - (int)top_rows.size(), s.width - 3);
    top_rows.insert(top_rows.end(), tail.begin(), tail.end());
    return top_rows;
}

// The choices keep their rows first; the checks give way when the screen is short, then the hints
Lines down_choices_view(const UiState& s, Lines top_rows, Lines found, int rows) {
    Lines options{section_row(tr("down_options"))};
    down_options(s, options);
    const int head_room = std::max(0, rows - (int)options.size());
    top_rows.insert(top_rows.end(), found.begin(), found.end());
    if ((int)top_rows.size() > head_room) top_rows.resize((size_t)head_room);
    top_rows.insert(top_rows.end(), options.begin(), options.end());
    Lines extras = free_port_hint(s);
    for (const std::string& extra : {std::string(), " " + dim(tr("down_waiting")), " " + dim(tr("down_ssh"))})
        extras.push_back(extra);
    for (const std::string& extra : extras)
        if ((int)top_rows.size() < rows) top_rows.push_back(extra);
    return top_rows;
}

}  // namespace

Lines view_server_down(const UiState& s, int rows) {
    Lines out;
    // A planned restart is not a failure: no list of checks and no options, only what is going on
    if (restarting(s)) return {" " + paint_info(tr("down_restarting"))};
    // The address says which server: the one of the settings or the one of --url. Long addresses wrap.
    const std::string title = s.server.error.empty() ? fill(tr("down_title"), s.api_url)
                                                     : fill(tr("down_title_why"), s.api_url, s.server.error);
    for (const std::string& l : wrap_lines(title, s.width - 3)) out.push_back(" " + paint_bad(l));
    if (!s.local) {
        out.emplace_back("");
        out.push_back(" " + dim(tr("msg_remote_readonly")));
        return out;
    }
    // Only what the client knows: the process of its pid file is gone and nothing stopped it
    if (s.ended_without_stop) out.push_back(" " + paint_bad(tr("down_ended")));
    for (std::string& l : failure_rows(s)) out.push_back(std::move(l));
    Lines found{section_row(tr("down_found"))};
    for (const Check& c : s.checks)
        for (std::string& l : check_rows(s, c)) found.push_back(std::move(l));
    if (s.checks.empty()) found.push_back("   " + dim(tr("down_checking")));
    return s.show_log ? down_log_view(s, std::move(out), std::move(found), rows)
                      : down_choices_view(s, std::move(out), std::move(found), rows);
}

// What the second row says: the model, its size, and how much of it a stopped download has already fetched
std::string recommendation_note(const UiState& s, const ModelCard* rec) {
    if (!rec) return tr("empty_load_none");
    const std::string note = fill(tr("empty_load_note"), rec->name, fdec(rec->size_gb));
    const uint64_t part = partial_bytes_of(s, rec->id);
    return part == 0 ? note : note + fill(tr("empty_load_partial"), fdec(static_cast<double>(part) / 1e9));
}

Lines view_empty(const UiState& s, int) {
    Lines out;
    out.push_back(" " + bold(tr("empty_welcome")));
    out.push_back(" " + tr("empty_need_model"));
    out.emplace_back("");
    const ModelCard* rec = recommended_card(s);
    out.push_back(option_row(s, 0, tr("empty_choose"), tr("empty_choose_note")));
    out.push_back(option_row(s, 1, tr("empty_load"), recommendation_note(s, rec)));
    out.emplace_back("");
    if (rec)
        if (const ModelCard* small = smaller_card(s, *rec))
            out.push_back(" " + fill(tr("empty_tip"), small->name, fdec(small->size_gb)));
    out.emplace_back("");
    out.push_back(" " + tr("empty_after"));
    for (const char* key : {"empty_after_1", "empty_after_2", "empty_after_3"}) out.push_back("   " + tr(key));
    return out;
}

Lines view_help(const UiState& s, int) {
    static const char* tab_keys[] = {"tab_start", "tab_models", "tab_agents", "tab_settings"};
    Lines out;
    out.push_back(" " + bold(tr("help_title")) + dim(" · " + tr("help_tab") + " " + tr(tab_keys[(int)s.tab])));
    out.push_back(section_row(tr("help_here")));
    const auto row = [&](const std::string& key, const std::string& text, const std::string& note = "") {
        out.push_back("   " + bold(top::fit(key, 8)) + cell(text, 28) + (note.empty() ? "" : dim(note)));
    };
    const auto row2 = [&](const std::string& k1, const std::string& t1, const std::string& k2, const std::string& t2,
                          int left_width = 24) {
        out.push_back("   " + bold(top::fit(k1, 8)) + cell(t1, left_width) + bold(top::fit(k2, 8)) + t2);
    };
    const std::string asks = " " + tr("help_asks_short");
    if (s.tab == Tab::Start) {
        row2("a", tr("k_agent"), "p", tr("help_project"), 28);
        row2("w", tr("k_switch") + asks, "l", tr("k_log"), 28);
        row2("u", tr("help_update") + asks, "c", tr("help_checks"), 28);
        row2("r", tr("help_restart") + asks, "R", tr("help_rollback"), 28);
        row2("x", tr("help_stop") + asks, "s", tr("help_start"), 28);
    } else if (s.tab == Tab::Models) {
        row("Enter", tr("k_switch_to"), tr("help_asks")), row("d", tr("k_download")),
            row("x", tr("k_remove"), tr("help_asks"));
        row("f t m", tr("help_filters")), row("/ s", tr("help_list"));
    } else if (s.tab == Tab::Agents) {
        row("Tab", tr("k_field")), row("←→", tr("k_pick_space")), row("w", tr("k_take_suggestion")),
            row("Enter", tr("k_start"));
    } else {
        row2("↑↓", tr("k_row"), "←→", tr("k_change"), 28);
        row2("Tab", tr("k_group"), "s", tr("k_save"), 28);
        row2("z", tr("k_recommended"), "r", tr("help_restart") + asks, 28);
        row2("w", tr("k_switch"), "0-9", tr("k_type_number"), 28);
    }
    out.push_back(section_row(tr("help_everywhere")));
    // Two entries per row so that the page fits 80 x 24
    row2("↑↓ j k", tr("help_move"), "Enter", tr("help_main"));
    row2("Esc ⌫", tr("help_back"), "Space", tr("help_toggle"));
    row2("1-4", tr("help_tabs"), "Tab", tr("help_next_field"));
    row2("?", tr("help_this"), "q", tr("help_close"));
    out.push_back(section_row(tr("help_words")));
    for (const char* key : {"help_w_token", "help_w_writes", "help_w_reads"}) out.push_back("   " + tr(key));
    for (const std::string& l : wrap_lines(tr("help_w_measured"), 74)) out.push_back("   " + l);
    out.push_back(" " + dim(tr("help_q_asks")));
    out.push_back(" " + dim(tr("help_licence")));
    return out;
}

Lines view_too_small(const UiState& s) {
    Lines out;
    out.push_back(" " + bold(tr("small_title")));
    out.emplace_back("");
    out.push_back(" " + fill(tr("small_need"), std::to_string(kMinWidth), std::to_string(kMinHeight)));
    out.push_back(" " + fill(tr("small_now"), std::to_string(s.width), std::to_string(s.height)));
    for (const std::string& l : wrap_lines(tr("small_hint"), std::max(s.width - 2, 10))) out.push_back(" " + l);
    out.emplace_back("");
    out.push_back(" " + bold("q") + " " + dim(tr("k_close")));
    out.resize((size_t)std::max(s.height, 1));
    for (std::string& row : out) row = top::fit(row, std::max(s.width, 1));
    return out;
}

}  // namespace tona::client
