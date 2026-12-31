// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Settings page: three questions (room for Tona, what closing does, how other programs connect) and the closed
// Advanced block. One column of lines; a page taller than the screen scrolls to keep the cursor row in view.
#include <algorithm>
#include <format>

#include "client/views/format.h"
#include "client/views/term.h"
#include "client/views/text.h"
#include "client/views/view.h"

namespace tona::client {

namespace {

constexpr int kLabelWidth = 18;
constexpr int kBottomRows = 3;  // status, help of the row, command

std::string gb(double v) { return std::format("{:g} GB", v); }

std::string radio(bool on, const std::string& label) { return std::string(on ? "(•) " : "( ) ") + label; }

std::string value_label(const std::string& choice) {
    const std::string t = tr("val_" + choice);
    return t == "val_" + choice ? choice : t;
}

// "(•) a  ( ) b  ( ) c" for the choices of a spec
std::string choice_radios(const Config& c, const SettingSpec& spec) {
    const std::string value = get_value(c, spec.key);
    std::string out;
    for (const std::string& choice : spec.choices)
        out += (out.empty() ? "" : "  ") + radio(choice == value, value_label(choice));
    return out;
}

// What a row of the page shows: its lines, and which of them the cursor row owns
struct Page {
    Lines lines;
    std::vector<int> row_line;  // line of each row of settings_rows()
};

void add_row(Page& p, const UiState& s, SettingsRow row, const std::string& text) {
    const bool focus = settings_focus(s) == row;
    p.row_line.push_back((int)p.lines.size());
    p.lines.push_back(focus ? paint_selected(text, s.width - 2) : text);
}

void add_text(Page& p, const std::string& text) { p.lines.push_back(text); }

void room_section(Page& p, const UiState& s) {
    add_text(p, " " + section_row(tr("sec_room")));
    const Room picked = closest_room(s.config);
    const std::pair<SettingsRow, Room> rooms[] = {{SettingsRow::RoomWork, Room::Work},
                                                  {SettingsRow::RoomBalanced, Room::Balanced},
                                                  {SettingsRow::RoomTona, Room::Tona}};
    const char* names[] = {"room_work", "room_balanced", "room_tona"};
    for (size_t i = 0; i < 3; i++)
        add_row(p, s, rooms[i].first, "   " + radio(picked == rooms[i].second, tr(names[i])));
    // A config without limits (0) says nothing yet; a machine without a card has no graphics part
    const double ram = s.config.s.ram_gb, vram = s.config.s.vram_gb;
    if (ram > 0 && vram > 0)
        add_text(p, "   " + dim(fill(tr("room_limits"), std::format("{:g}", ram), std::format("{:g}", vram))));
    else if (ram > 0)
        add_text(p, "   " + dim(fill(tr("room_limits_ram"), std::format("{:g}", ram))));
    if (room_of(s.config) == Room::Custom)
        add_text(p, "   " + paint_warn(
                                fill(tr("room_custom"), get_value(s.config, "use"), get_value(s.config, "priority"))));
}

void close_section(Page& p, const UiState& s) {
    add_text(p, "");
    add_text(p, " " + section_row(tr("sec_close")));
    add_row(p, s, SettingsRow::Close, "   " + choice_radios(s.config, *find_setting("close")));
}

void connect_section(Page& p, const UiState& s) {
    add_text(p, "");
    add_text(p, " " + section_row(tr("sec_connect")));
    const std::string base = s.api_url.empty() ? "http://127.0.0.1:8662" : s.api_url;
    add_text(p, "   " + dim(cell(tr("api_address"), 10)) + paint_info(base) + "    " + dim(tr("api_openai_hint")));
    add_text(p, "   " + dim(cell(tr("api_key"), 10)) + api_key_display(s));
    const bool on = s.config.s.api_key || s.config.s.network;
    const std::string note = s.config.s.network ? "  " + dim(tr("set_api_key_lan")) : "";
    add_row(p, s, SettingsRow::OnlyKey, "   " + std::string(on ? "[x] " : "[ ] ") + tr("set_api_key") + note);
}

std::string automatic_label(const UiState& s, const AutoPlan& plan) {
    if (!plan.known) return "";
    const bool all =
        is_automatic(s.config, plan, "ram_gb") && is_automatic(s.config, plan, "vram_gb") && s.config.s.ctx_auto;
    return all ? " " + tr("adv_all_auto") : " " + tr("adv_changed");
}

// "(•) automatic  ( ) ◂ 46 GB ▸": a limit that is the planned one is automatic, any other number is a limit set by hand
std::string limit_text(const UiState& s, const AutoPlan& plan, const std::string& key, const SettingSpec& spec,
                       bool focus) {
    const std::string value = get_value(s.config, key);
    if (focus && s.settings.editing) return s.settings.edit + "_ GB  " + dim(tr("val_typing"));
    if (to_double(value) < spec.min && !plan.known) return "◂ " + tr("val_unset") + " ▸";
    const auto number = [&] { return "◂ " + gb(to_double(value)) + " ▸"; };
    if (!plan.known) return number();
    const bool automatic = is_automatic(s.config, plan, key);
    const std::string planned = gb(key == "ram_gb" ? plan.ram_gb : plan.vram_gb);
    return radio(automatic, tr("val_auto")) + "  " + radio(!automatic, automatic ? "◂ " + planned + " ▸" : number());
}

void advanced_section(Page& p, const UiState& s, const AutoPlan& plan) {
    add_text(p, "");
    const bool open = s.settings.advanced;
    add_row(p, s, SettingsRow::Advanced,
            std::string(" ") + (open ? "▾ " : "▸ ") + tr("sec_advanced") + automatic_label(s, plan));
    if (!open) return;
    const std::string pad = "    ";
    const auto label = [&](const char* key) { return pad + cell(tr(key), kLabelWidth) + " "; };
    const bool editing = s.settings.editing;
    const SettingsRow focus = settings_focus(s);
    add_row(p, s, SettingsRow::Memory,
            label("set_ram_gb") +
                limit_text(s, plan, "ram_gb", *find_setting("ram_gb"), editing && focus == SettingsRow::Memory));
    add_row(p, s, SettingsRow::Graphics,
            label("set_vram_gb") +
                limit_text(s, plan, "vram_gb", *find_setting("vram_gb"), editing && focus == SettingsRow::Graphics));
    add_row(p, s, SettingsRow::Context, label("set_context") + choice_radios(s.config, *find_setting("context")));
    if (s.config.s.ctx_auto && s.server.up && s.server.n_ctx > 0)
        add_text(p, pad + std::string(kLabelWidth + 1, ' ') + dim(fill(tr("adv_ctx_now"), fnum(s.server.n_ctx))));
    add_row(p, s, SettingsRow::Thinking, label("set_effort") + choice_radios(s.config, *find_setting("effort")));
    const std::string cache = get_value(s.config, "prompt_cache_gb");
    const std::string saved = editing && focus == SettingsRow::SavedChats
                                  ? s.settings.edit + "_ GB  " + dim(tr("val_typing"))
                                  : "◂ " + gb(to_double(cache)) + " ▸ " + tr("adv_on_disk");
    add_row(p, s, SettingsRow::SavedChats, label("set_prompt_cache_gb") + saved);
    const std::string port =
        editing && focus == SettingsRow::Port
            ? s.settings.edit + "_  " + dim(tr("val_typing"))
            : get_value(s.config, "port") + (focus == SettingsRow::Port ? "  " + dim(tr("val_typed")) : "");
    add_row(p, s, SettingsRow::Port, label("set_port") + port);
    if (is_hip_backend(s.config.s.backend)) {
        const bool awake = get_value(s.config, "clock_hold") == "on";
        add_row(p, s, SettingsRow::KeepAwake, pad + std::string(awake ? "[x] " : "[ ] ") + tr("set_clock_hold"));
    }
    add_text(p, pad + dim(tr("adv_all_back")));
}

// Saved changes: what the server does with them. The restart waits for an idle server; a window closed before that
// leaves the change for the next start.
std::string settings_status(const SettingsForm& f) {
    using Saved = SettingsForm::Saved;
    if (f.dirty) return " " + paint_warn(tr("set_unsaved"));
    switch (f.saved) {
        case Saved::Saved:
            return " " + dim(tr("set_saved"));
        case Saved::Waiting:
            return " " + dim(tr("set_waiting"));
        case Saved::Applied:
            return " " + dim(tr("set_applied"));
        case Saved::Not:
            break;
    }
    return "";
}

std::string help_key(SettingsRow row) {
    switch (row) {
        case SettingsRow::RoomWork:
        case SettingsRow::RoomBalanced:
        case SettingsRow::RoomTona:
            return "sethelp_room";
        case SettingsRow::Advanced:
            return "sethelp_advanced";
        default:
            break;
    }
    const SettingSpec* spec = find_setting(settings_key(row));
    return spec ? spec->help : "";
}

std::string command_line(const UiState& s, SettingsRow row) {
    const std::string key = settings_key(row);
    if (!key.empty())
        return " " + dim(tr("set_command") + " ") +
               paint_info("tona config set " + key + " " + get_value(s.config, key));
    if (row == SettingsRow::Advanced) return "";
    const std::string use = row == SettingsRow::RoomTona ? "server" : "desktop";
    const std::string priority = row == SettingsRow::RoomWork   ? "work"
                                 : row == SettingsRow::RoomTona ? "tona"
                                                                : "balanced";
    return " " + dim(tr("set_command") + " ") +
           paint_info("tona config set use " + use + "; tona config set priority " + priority);
}

}  // namespace

Lines view_settings(const UiState& s, int rows_available) {
    const AutoPlan plan = auto_plan(s.config, own_vram_bytes(s));
    Page page;
    room_section(page, s);
    close_section(page, s);
    connect_section(page, s);
    advanced_section(page, s, plan);

    const int body = std::max(1, rows_available - kBottomRows);
    const int total = (int)page.lines.size();
    const size_t at = std::min(s.settings.row, page.row_line.size() - 1);
    const int focus_line = page.row_line[at];
    const int first = std::clamp(focus_line + 3 - body, 0, std::max(0, total - body));
    Lines out;
    for (int i = first; i < std::min(total, first + body); i++) out.push_back(page.lines[(size_t)i]);
    while ((int)out.size() < body) out.emplace_back("");
    const SettingsRow row = settings_focus(s);
    out.push_back(settings_status(s.settings));
    const std::string help = help_key(row);
    out.push_back(help.empty() ? "" : " " + dim(tr(help)));
    out.push_back(command_line(s, row));
    return out;
}

}  // namespace tona::client
