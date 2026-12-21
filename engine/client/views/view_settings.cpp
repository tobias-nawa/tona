// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Settings page: groups on the left, the rows of the chosen group on the right
#include <algorithm>
#include <format>

#include "client/views/format.h"
#include "client/views/term.h"
#include "client/views/text.h"
#include "client/views/view.h"

namespace tona::client {

namespace {

constexpr int kGroupWidth = 20;
constexpr int kLabelWidth = 18;
constexpr int kHelpWidth = 54;

std::string value_label(const std::string& choice) {
    const std::string t = tr("val_" + choice);
    return t == "val_" + choice ? choice : t;
}

std::string value_text(const Config& c, const SettingSpec& spec, const SettingsForm& f, bool focus) {
    if (focus && f.editing)
        return f.edit + "_" + (spec.unit.empty() ? "" : " " + spec.unit) + "  " + dim(tr("val_typing"));
    const std::string value = get_value(c, spec.key);
    if (typed_number(spec)) return value + "  " + dim(tr("val_typed"));
    // An old config can hold 0 where the limit has a floor: "0 GB" reads as a limit of nothing. The arrows still work.
    if (spec.kind == Kind::Number && to_double(value) < spec.min) return "◀ " + tr("val_unset") + " ▶";
    if (spec.kind == Kind::Number) return "◀ " + value + (spec.unit.empty() ? "" : " " + spec.unit) + " ▶";
    if (spec.kind == Kind::Toggle)
        return std::string(value == "on" ? "[x] " : "[ ] ") + tr("val_" + std::string(value == "on" ? "on" : "off"));
    std::string out;
    for (const std::string& choice : spec.choices)
        out += (out.empty() ? "" : "  ") + std::string(choice == value ? "(•) " : "( ) ") + value_label(choice);
    return out;
}

Lines right_pane(const UiState& s, const std::vector<const SettingSpec*>& rows) {
    Lines out;
    for (size_t i = 0; i < rows.size(); i++) {
        const SettingSpec& spec = *rows[i];
        const bool focus = i == s.settings.row;
        const std::string label = cell(tr("set_" + spec.key), kLabelWidth);
        const std::string row = label + " " + value_text(s.config, spec, s.settings, focus);
        out.push_back(focus ? paint_selected(row, 57) : row);
        // the help of the row under the cursor only: the others are one line each
        if (focus)
            for (const std::string& l : wrap_lines(tr(spec.help), kHelpWidth)) out.push_back("   " + dim(l));
    }
    return out;
}

// The addresses and the key for programs that talk to the server directly; shown under the rows of the Access group
Lines direct_api_rows(const UiState& s) {
    const std::string base = s.api_url.empty() ? "http://127.0.0.1:8662" : s.api_url;
    Lines out;
    out.emplace_back("");
    out.push_back(dim(tr("api_title")));
    out.push_back("   " + dim(cell(tr("api_openai"), 10)) + paint_info(base + "/v1"));
    out.push_back("   " + dim(cell(tr("api_anthropic"), 10)) + paint_info(base));
    out.push_back("   " + dim(cell(tr("api_key"), 10)) + api_key_display(s));
    return out;
}

// "saved" only after a save in this session, "applied" once a restart has carried it out; before that the page says
// what a change needs
std::string settings_status(const SettingsForm& f) {
    using Saved = SettingsForm::Saved;
    if (f.dirty) return " " + paint_warn(tr("set_unsaved")) + "  " + dim(tr("set_applies"));
    if (f.saved == Saved::Saved) return " " + dim(tr("set_saved")) + "  " + dim(tr("set_applies"));
    if (f.saved == Saved::Applied) return " " + dim(tr("set_applied"));
    return " " + dim(tr("set_applies"));
}

}  // namespace

Lines view_settings(const UiState& s, int rows_available) {
    const std::vector<std::string> groups = setting_groups();
    const std::vector<const SettingSpec*> rows = group_rows(s.settings.group);
    Lines right = right_pane(s, rows);
    if (groups[std::min(s.settings.group, groups.size() - 1)] == "group_access")
        for (std::string& l : direct_api_rows(s)) right.push_back(std::move(l));
    Lines out;
    const int body = rows_available - 4;
    for (int i = 0; i < body; i++) {
        std::string left(kGroupWidth, ' ');
        if ((size_t)i < groups.size()) {
            const bool active = (size_t)i == s.settings.group;
            left = active ? " " + paint_selected("▸ " + cell(tr(groups[(size_t)i]), kGroupWidth - 4), kGroupWidth - 2) +
                                " "
                          : "   " + cell(tr(groups[(size_t)i]), kGroupWidth - 3);
        }
        out.push_back(left + dim("│") + " " + ((size_t)i < right.size() ? right[(size_t)i] : ""));
    }
    out.emplace_back("");
    out.push_back(settings_status(s.settings));
    const size_t row = std::min(s.settings.row, rows.empty() ? 0 : rows.size() - 1);
    if (!rows.empty()) {
        const SettingSpec& spec = *rows[row];
        out.push_back(" " + dim(tr("set_command") + " ") +
                      paint_info("tona config set " + spec.key + " " + get_value(s.config, spec.key)));
    }
    return out;
}

}  // namespace tona::client
