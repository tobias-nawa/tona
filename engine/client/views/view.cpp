// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/views/view.h"

#include <algorithm>
#include <format>

#include "client/views/format.h"
#include "client/views/term.h"
#include "client/views/text.h"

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
    if (nothing_installed(s))
        return {{"↑↓", tr("k_choose")}, {"Enter", tr("k_continue")}, {"q", tr("k_close")}, {"?", tr("k_help")}};
    if (!s.server.up) {
        if (!s.local) return {{"q", tr("k_close")}, {"?", tr("k_help")}};
        return {{"↑↓", tr("k_choose")},
                {"Enter", tr("k_run")},
                {"l", tr("k_log")},
                {"q", tr("k_close")},
                {"?", tr("k_help")}};
    }
    if (!s.local) return {{"a", tr("k_agent")}, {"q", tr("k_close")}, {"?", tr("k_help")}};
    return {{"a", tr("k_agent")},   {"w", tr("k_switch")}, {"u", tr("k_update")},
            {"r", tr("k_restart")}, {"q", tr("k_close")},  {"?", tr("k_help")}};
}

KeyHints page_hints(const UiState& s) {
    switch (s.tab) {
        case Tab::Start:
            return start_hints(s);
        case Tab::Models:
            if (s.list.typing)
                return {
                    {"", tr("k_type_search")}, {"↑↓", tr("k_choose")}, {"Enter", tr("k_keep")}, {"Esc", tr("k_clear")}};
            return {{"↑↓", tr("k_move")},  {"Enter", tr("k_switch_to")}, {"d", tr("k_download")}, {"x", tr("k_remove")},
                    {"f", tr("k_filter")}, {"/", tr("k_search")},        {"s", tr("k_sort")},     {"?", tr("k_help")}};
        case Tab::Agents:
            return {{"Tab", tr("k_field")},   {"←→", tr("k_pick")},  {"w", tr("k_take_suggestion")},
                    {"Enter", tr("k_start")}, {"Esc", tr("k_back")}, {"?", tr("k_help")}};
        case Tab::Settings:
            return {{"↑↓", tr("k_row")}, {"←→", tr("k_change")},     {"Tab", tr("k_group")},
                    {"s", tr("k_save")}, {"z", tr("k_recommended")}, {"?", tr("k_help")}};
    }
    return {};
}

KeyHints footer_hints(const UiState& s) {
    if (s.modal == Modal::Help) return {{"Esc", tr("k_back")}};
    if (s.modal == Modal::Confirm) return {{"Enter", tr("k_do")}, {"Esc", tr("k_cancel")}};
    if (s.modal == Modal::Policy)
        return {{"↑↓", tr("k_row")}, {"Space", tr("k_page")}, {"Enter", tr("k_accept")}, {"Esc", tr("k_decline")}};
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
    const int rows = s.height - 4;  // header, top rule, bottom rule/message, keys
    Lines screen;
    screen.push_back(header_line(s));
    screen.push_back(rule_line(s.width));
    Lines body = content(s, rows);
    body.resize((size_t)rows);
    for (std::string& row : body) screen.push_back(std::move(row));
    screen.push_back(s.message.empty() ? rule_line(s.width) : " " + paint_warn(s.message));
    screen.push_back(hint_row(footer_hints(s)));
    draw_dialog(s, screen);
    for (std::string& row : screen) row = top::fit(row, s.width);
    return screen;
}

}  // namespace tona::client
