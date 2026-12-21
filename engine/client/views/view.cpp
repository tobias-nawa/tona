// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/views/view.h"

#include <algorithm>
#include <format>

#include "client/views/format.h"
#include "client/views/term.h"
#include "client/views/text.h"
#include "core/catalog.h"

namespace tona::client {

namespace {

std::string tab_bar(const UiState& s) {
    static const char* keys[] = {"tab_start", "tab_models", "tab_agents", "tab_settings"};
    std::string bar = " " + bold("tona") + "  ";
    for (int i = 0; i < 4; i++) {
        const std::string label = std::format(" {} {} ", i + 1, tr(keys[i]));
        bar += (int)s.tab == i ? paint_active(label) : dim(label);
    }
    return bar;
}

std::string with_model(const std::string& prefix, const std::string& name, int max_width) {
    if (name.empty()) return prefix;
    const int avail = max_width - top::width(prefix) - 3;  // " · " separator
    if (avail < 4) return prefix;
    const std::string shown = top::width(name) <= avail ? name : cell(name, avail);
    return prefix + dim(" · ") + bold(shown);
}

std::string status_badge(const UiState& s, int max_width) {
    const ServerView& v = s.server;
    if (nothing_installed(s)) return paint_info("● " + tr("status_ready")) + dim(" · no model");
    if (!v.up && restarting(s)) return paint_info("▸ " + tr("status_restarting"));
    if (!v.up) return paint_bad("● " + tr("status_down"));
    if (v.unloaded) return with_model(paint_info("● " + tr("status_unloaded")), loaded_name(s), max_width);
    if (v.loading()) {
        const std::string head =
            paint_info("▸ " + tr("status_loading") + " " + std::format("{:.0f}%", 100 * v.load_fraction()));
        return with_model(head, loaded_name(s), max_width);
    }
    if (!v.error.empty()) return paint_bad("● " + tr("status_load_failed"));
    return with_model(paint_ok("● " + tr("status_up")), loaded_name(s), max_width);
}

std::string header_line(const UiState& s) {
    const std::string left = tab_bar(s);
    const int max_right = std::max(0, s.width - 1 - top::width(left) - 2);
    return lr_line(left, status_badge(s, max_right), s.width);
}

KeyHints start_hints(const UiState& s) {
    // A planned restart shows no options, and with the log open only l acts: a key in the footer must act
    if (!s.server.up && restarting(s)) return {{"q", tr("k_close")}, {"?", tr("k_help")}};
    if (!s.server.up && s.local && s.show_log && !nothing_installed(s))
        return {{"l", tr("k_back")}, {"q", tr("k_close")}, {"?", tr("k_help")}};
    if (nothing_installed(s))
        return {{"↑↓", tr("k_choose")}, {"Enter", tr("k_continue")}, {"q", tr("k_close")}, {"?", tr("k_help")}};
    if (!s.server.up) {
        if (!s.local) return {{"q", tr("k_close")}, {"?", tr("k_help")}};
        KeyHints hints{{"↑↓", tr("k_choose")}, {"Enter", tr("k_run")}, {"s", tr("k_start")}};
        if (s.has_log) hints.emplace_back("l", tr("k_log"));
        hints.emplace_back("q", tr("k_close")), hints.emplace_back("?", tr("k_help"));
        return hints;
    }
    if (!s.local) return {{"a", tr("k_agent")}, {"q", tr("k_close")}, {"?", tr("k_help")}};
    return {{"a", tr("k_agent")}, {"w", tr("k_switch")}, {"u", tr("k_update")}, {"r", tr("k_restart")},
            {"x", tr("k_stop")},  {"l", tr("k_log")},    {"q", tr("k_close")},  {"?", tr("k_help")}};
}

// The arrows move the cursor of the group only when the group has a second row
// A search that finds nothing leaves no row to choose
bool list_has_cursor(const UiState& s) {
    install::list::ListState state = s.list;
    const std::vector<ModelRow> rows = model_rows(s);
    return install::list::layout(model_list_input(s, rows), state, models_list_width(s), models_list_rows(s)).current;
}

// The keys of the Models page: those of a row only where the cursor is on one (no match, no row key), and no switch
// for an audio model (it is not the main model)
KeyHints models_hints(const UiState& s) {
    const std::vector<ModelRow> rows = model_rows(s);
    const ModelRow* row = list_has_cursor(s) ? selected_model(s, rows) : nullptr;
    KeyHints hints;
    if (row) hints.emplace_back("↑↓", tr("k_move"));
    if (row && !install::is_audio_model(row->card->id)) hints.emplace_back("Enter", tr("k_switch_to"));
    if (row) hints.emplace_back("d", tr("k_download")), hints.emplace_back("x", tr("k_remove"));
    for (const auto& h :
         KeyHints{{"f", tr("k_filter")}, {"/", tr("k_search")}, {"s", tr("k_sort")}, {"?", tr("k_help")}})
        hints.push_back(h);
    return hints;
}

KeyHints settings_hints(const UiState& s) {
    KeyHints hints;
    if (s.settings.editing)
        return {{"0-9", tr("k_type")},
                {".", tr("k_point")},
                {"⌫", tr("k_erase")},
                {"Enter", tr("k_set")},
                {"Esc", tr("k_drop")}};
    if (group_rows(s.settings.group).size() > 1) hints.emplace_back("↑↓", tr("k_row"));
    for (const auto& h :
         KeyHints{{"←→", tr("k_change")}, {"Tab", tr("k_group")}, {"s", tr("k_save")}, {"z", tr("k_recommended")}})
        hints.push_back(h);
    if (s.local) hints.emplace_back("r", tr("k_restart"));
    hints.emplace_back("v", tr("k_key")), hints.emplace_back("?", tr("k_help"));
    return hints;
}

// ←→ chooses on the agent, the tools and the effort; the project field takes text; the model field has no choice
KeyHints agents_hints(const UiState& s) {
    const int field = s.agents.field;
    if (field == AgentForm::Project) return {{"", tr("k_type_folder")}, {"Tab", tr("k_field")}, {"Esc", tr("k_back")}};
    KeyHints hints{{"Tab", tr("k_field")}};
    if (field != AgentForm::Model) hints.emplace_back("←→", tr("k_pick"));
    if (s.local && suggest_model(s)) hints.emplace_back("w", tr("k_take_suggestion"));
    if (agent_is_installed(s)) hints.emplace_back("Enter", tr("k_start"));
    for (const auto& h : KeyHints{{"Esc", tr("k_back")}, {"?", tr("k_help")}}) hints.push_back(h);
    return hints;
}

KeyHints page_hints(const UiState& s) {
    switch (s.tab) {
        case Tab::Start:
            return start_hints(s);
        case Tab::Models:
            if (s.list.typing) {
                KeyHints hints{{"", tr("k_type_search")}};
                if (list_has_cursor(s)) hints.emplace_back("↑↓", tr("k_choose"));
                hints.emplace_back("Enter", tr("k_keep")), hints.emplace_back("Esc", tr("k_clear"));
                return hints;
            }
            return models_hints(s);
        case Tab::Agents:
            return agents_hints(s);
        case Tab::Settings:
            return settings_hints(s);
    }
    return {};
}

KeyHints footer_hints(const UiState& s) {
    if (s.modal == Modal::Help) return {{"Esc", tr("k_back")}};
    if (s.modal == Modal::Confirm) return {{"Enter", tr("k_do")}, {"Esc", tr("k_cancel")}};
    if (s.modal == Modal::Policy) {
        KeyHints hints;  // only what acts: the text scrolls while there is more of it, accepts when it is here
        const int last = std::max(0, (int)policy_lines(s).size() - kPolicyRows);
        if (last > 0) hints.emplace_back("↑↓", tr("k_row"));
        if (s.policy_scroll < last) hints.emplace_back("Space", tr("k_page"));
        if (s.policy.state == PolicyView::State::Ready) hints.emplace_back("Enter", tr("k_accept"));
        hints.emplace_back("Esc", tr("k_decline"));
        return hints;
    }
    if (s.modal == Modal::Close)
        return {{"↑↓", tr("k_choose")}, {"Enter", tr("k_run")}, {"s", tr("k_stop_server")}, {"Esc", tr("k_cancel")}};
    return page_hints(s);
}

Lines content(const UiState& s, int rows) {
    if (s.modal == Modal::Help) return view_help(s, rows);
    switch (s.tab) {
        case Tab::Start:
            if (nothing_installed(s)) return view_empty(s, rows);
            return s.server.up ? view_start(s, rows) : view_server_down(s, rows);
        case Tab::Models:
            return view_models(s, rows);
        case Tab::Agents:
            return view_agents(s, rows);
        case Tab::Settings:
            return view_settings(s, rows);
    }
    return {};
}

void draw_dialog(const UiState& s, Lines& screen) {
    if (s.modal == Modal::Confirm) overlay(screen, dialog_confirm(s), 4, 6);
    if (s.modal == Modal::Close) overlay(screen, dialog_close(s), 4, 3);
    if (s.modal == Modal::Policy) overlay(screen, dialog_policy(s), 1, 4);
}

}  // namespace

Lines render(const UiState& s) {
    if (s.width < kMinWidth || s.height < kMinHeight) return view_too_small(s);
    // A message longer than the screen is wide takes a second row from the page: its reason comes last ("Switching
    // model: the drafter ... is not installed") and a cut would drop it
    Lines message = s.message.empty() ? Lines{} : wrap_lines(s.message, s.width - 2);
    if (message.size() > 2) message.resize(2), message[1] += " …";
    const int rows = s.height - 3 - std::max(1, (int)message.size());  // header, top rule, rule or message, keys
    Lines screen;
    screen.push_back(header_line(s));
    screen.push_back(rule_line(s.width));
    Lines body = content(s, rows);
    body.resize((size_t)rows);
    for (std::string& row : body) screen.push_back(std::move(row));
    if (message.empty()) screen.push_back(rule_line(s.width));
    for (const std::string& l : message) screen.push_back(" " + paint_warn(l));
    screen.push_back(hint_row(footer_hints(s)));
    draw_dialog(s, screen);
    for (std::string& row : screen) row = top::fit(row, s.width);
    return screen;
}

}  // namespace tona::client
