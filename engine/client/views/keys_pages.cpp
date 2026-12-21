// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The keys of each page of the control centre
#include <algorithm>

#include "client/agents/agent.h"
#include "client/views/keys_internal.h"
#include "client/views/text.h"
#include "core/catalog.h"

namespace tona::client {

namespace {

Action act(ActionKind k, std::string arg = "") { return {k, std::move(arg)}; }

void move_cursor(int& cursor, Key key, int count) {
    if (key.code == KeyCode::Up || (key.code == KeyCode::Char && key.ch == 'k')) cursor = std::max(0, cursor - 1);
    if (key.code == KeyCode::Down || (key.code == KeyCode::Char && key.ch == 'j'))
        cursor = std::min(std::max(0, count - 1), cursor + 1);
}

bool is_char(Key key, char c) { return key.code == KeyCode::Char && key.ch == c; }
bool is_move(Key key) {
    return key.code == KeyCode::Up || key.code == KeyCode::Down || is_char(key, 'j') || is_char(key, 'k');
}

// The log view closes with the key that opened it, and with Esc
bool leaves_log(Key key) { return is_char(key, 'l') || key.code == KeyCode::Esc; }

// Start

// Server down: start (or try again), another port when the configured one is taken, read the log
bool start_server_down(UiState& s, Key key, Action& out) {
    if (!s.local || restarting(s)) return false;  // a planned restart shows no options: no key picks one
    if (s.show_log) return leaves_log(key) ? (out = act(ActionKind::ToggleLog), true) : false;  // only l and Esc act
    if (is_char(key, 's')) return out = act(ActionKind::StartServer), true;  // the Stop dialog promises "Start: key s"
    // The rows are the ones view_server_down shows; the first starts on the configured port
    const std::vector<ActionKind> rows = down_actions(s);
    if (is_move(key)) return move_cursor(s.start_cursor, key, (int)rows.size()), true;
    if (is_char(key, 'l')) return out = act(ActionKind::ToggleLog), true;
    if (key.code != KeyCode::Enter) return false;
    out = act(rows[(size_t)std::clamp(s.start_cursor, 0, (int)rows.size() - 1)]);
    return true;
}

// First start: nothing installed
bool start_empty(UiState& s, Key key, Action& out) {
    if (is_move(key)) return move_cursor(s.start_cursor, key, 2), true;
    if (key.code != KeyCode::Enter) return false;
    const ModelCard* rec = recommended_card(s);
    if (s.start_cursor == 0 || !rec)
        out = act(ActionKind::RunInstaller);
    else
        out = ask_for(s, Ask::Download, rec->id);
    return true;
}

bool is_local_start_key(char ch) { return ch == 'u' || ch == 'c' || ch == 'R' || ch == 'r' || ch == 'x' || ch == 's'; }

bool start_local_key(UiState& s, char ch, Action& out) {
    if (ch == 'u')
        return out = s.update.available ? ask_for(s, Ask::Update, "") : act(ActionKind::UpdateKey, "u"), true;
    if (ch == 'c' || ch == 'R') return out = act(ActionKind::UpdateKey, ch == 'R' ? "r" : "c"), true;
    if (ch == 'r') return out = ask_for(s, Ask::Restart, ""), true;
    if (ch == 'x') return out = ask_for(s, Ask::StopServer, ""), true;
    if (ch == 's') return (out = s.server.up ? Action{} : act(ActionKind::StartServer)), true;
    return false;
}

bool start_running(UiState& s, Key key, Action& out) {
    if (s.show_log && key.code == KeyCode::Esc) return out = act(ActionKind::ToggleLog), true;
    if (key.code != KeyCode::Char) return false;
    if (is_local_start_key(key.ch)) {
        if (!s.local) return s.message = tr("msg_remote_readonly"), true;
        return start_local_key(s, key.ch, out);
    }
    if (key.ch == 'a') return s.tab = Tab::Agents, true;
    if (key.ch == 'l') return out = act(ActionKind::ToggleLog), true;
    if (key.ch == 'p') return s.project_view = (s.project_view + 1) % ((int)s.projects.size() + 1), true;
    return false;
}

bool handle_start(UiState& s, Key key, Action& out) {
    if (nothing_installed(s)) return start_empty(s, key, out);
    if (!s.server.up) return start_server_down(s, key, out);
    return start_running(s, key, out);
}

// Models

void cycle(size_t& index, size_t count) { index = count ? (index + 1) % count : 0; }

bool models_enter(UiState& s, const ModelRow& row, Action& out) {
    const ModelCard& c = *row.card;
    if (row.section == ModelRow::Section::Coming)
        s.message = tr("msg_coming");
    else if (row.loaded)
        s.message = tr("msg_already_loaded");
    else if (row.section == ModelRow::Section::ToDownload)
        s.message = tr("msg_download_first");
    else if (install::is_audio_model(c.id))
        return true;  // the hint line says what the model is used for; there is nothing to switch to
    else if (!s.local)
        s.message = tr("msg_remote_readonly");
    else
        out = ask_for(s, Ask::SwitchModel, c.id);
    return true;
}

// f task, t language, m size: each starts the list again at the top
bool models_filter_key(UiState& s, char ch) {
    if (ch == 'f')
        cycle(s.filter.task, s.offer.tasks.size() + 1);
    else if (ch == 't')
        cycle(s.filter.language, filter_languages(s).size());
    else if (ch == 'm')
        s.filter.fits_only = !s.filter.fits_only;
    else
        return false;
    s.list.cursor_id.clear(), s.list.scroll = 0;
    return true;
}

install::list::Input list_input(Key key) {
    using In = install::list::Input;
    switch (key.code) {
        case KeyCode::Up:
            return {In::Up, ""};
        case KeyCode::Down:
            return {In::Down, ""};
        case KeyCode::PageUp:
            return {In::PageUp, ""};
        case KeyCode::PageDown:
            return {In::PageDown, ""};
        case KeyCode::Home:
            return {In::Home, ""};
        case KeyCode::End:
            return {In::End, ""};
        case KeyCode::Enter:
            return {In::Enter, ""};
        case KeyCode::Esc:
            return {In::Esc, ""};
        case KeyCode::Backspace:
            return {In::Backspace, ""};
        case KeyCode::Char:
            return {In::Text, std::string(1, key.ch)};
        default:
            return {In::Text, ""};
    }
}

// The list takes a key (cursor, search, sort); the scroll follows the cursor for the size of the terminal
bool models_list_key(UiState& s, Key key) {
    const std::vector<ModelRow> rows = model_rows(s);
    const install::list::ListInput in = model_list_input(s, rows);
    if (key.code == KeyCode::Left || key.code == KeyCode::Right || key.code == KeyCode::Tab) return false;
    // The list of the installer hides rows that are too large with h; here the size filter (m) does it
    if (key.code == KeyCode::Char && key.ch == 'h') return false;
    if (!install::list::handle_key(in, s.list, list_input(key))) return false;
    install::list::layout(in, s.list, models_list_width(s), models_list_rows(s));
    return true;
}

bool handle_models(UiState& s, Key key, Action& out) {
    const std::vector<ModelRow> rows = model_rows(s);
    const ModelRow* row = selected_model(s, rows);
    if (key.code == KeyCode::Enter) return row ? models_enter(s, *row, out) : true;
    if (key.code == KeyCode::Char) {
        if (models_filter_key(s, key.ch)) return true;
        switch (key.ch) {
            case 'd':
                // the confirmation shows the licence before anything is fetched
                if (!row) return true;
                if (row->section == ModelRow::Section::ToDownload)
                    out = ask_for(s, Ask::Download, row->card->id);
                else
                    s.message = tr(row->section == ModelRow::Section::Coming ? "msg_coming" : "msg_on_disk");
                return true;
            case 'x':
                if (row && row->section == ModelRow::Section::Installed && !row->loaded)
                    out = ask_for(s, Ask::Remove, row->card->id);
                else if (row)
                    s.message = tr("msg_cannot_remove");
                return true;
            default:
                break;
        }
    }
    return models_list_key(s, key);
}

// Agents

bool agent_field_visible(const AgentForm& f, int field) {
    if (field == AgentForm::Tools) return agent_supports_tools(f.agent);
    if (field == AgentForm::Effort) return agent_supports_effort(f.agent);
    return true;
}

// Tab and the arrows between the visible fields; the value of the field changes with left, right and Space
bool agents_move_field(AgentForm& f, Key key) {
    const bool next = key.code == KeyCode::Tab || key.code == KeyCode::Down || is_char(key, 'j');
    const bool prev = key.code == KeyCode::BackTab || key.code == KeyCode::Up || is_char(key, 'k');
    if (!next && !prev) return false;
    const int delta = next ? 1 : AgentForm::FieldCount - 1;
    do {
        f.field = (f.field + delta) % AgentForm::FieldCount;
    } while (!agent_field_visible(f, f.field));
    return true;
}

bool agents_change_value(AgentForm& f, Key key) {
    const int step = key.code == KeyCode::Right ? 1 : key.code == KeyCode::Left ? -1 : 0;
    const bool space = is_char(key, ' ');
    if (f.field == AgentForm::Agent) f.agent = std::clamp(f.agent + step, 0, 3);
    if (f.field == AgentForm::Effort && agent_supports_effort(f.agent)) f.effort = std::clamp(f.effort + step, 0, 2);
    if (f.field == AgentForm::Tools && agent_supports_tools(f.agent) && (step || space)) f.all_tools = !f.all_tools;
    return step != 0 || space;
}

bool handle_agents(UiState& s, Key key, Action& out) {
    if (is_char(key, 'v')) return s.show_api_key = !s.show_api_key, true;
    if (agents_move_field(s.agents, key)) return true;
    if (key.code == KeyCode::Enter) {
        if (agent_is_installed(s)) return out = act(ActionKind::LaunchAgent), true;
        return s.message = client::fill(tr("agents_not_installed"), agent_label(s.agents.agent), kAgentDocs), true;
    }
    return agents_change_value(s.agents, key);
}

// Settings

bool settings_change(UiState& s, int direction) {
    const std::vector<const SettingSpec*> rows = group_rows(s.settings.group);
    if (rows.empty()) return true;
    const SettingSpec& spec = *rows[std::min(s.settings.row, rows.size() - 1)];
    const std::string value = step_value(s.config, spec, direction);
    if (value == get_value(s.config, spec.key)) return true;  // at the end of its range: nothing changed
    if (const std::string err = set_value(s.config, spec.key, value); !err.empty())
        s.message = err;
    else
        s.settings.dirty = true;
    return true;
}

const SettingSpec* focused_spec(const UiState& s) {
    const std::vector<const SettingSpec*> rows = group_rows(s.settings.group);
    return rows.empty() ? nullptr : rows[std::min(s.settings.row, rows.size() - 1)];
}

// A number typed in: digits and one point, Backspace, Enter sets it (checked like `tona config set`), Esc drops it
bool edit_number(UiState& s, Key key) {
    SettingsForm& f = s.settings;
    const SettingSpec* spec = focused_spec(s);
    if (key.code == KeyCode::Esc || !spec) return f.editing = false, f.edit.clear(), true;
    if (key.code == KeyCode::Backspace) return f.edit.empty() ? void() : f.edit.pop_back(), true;
    if (key.code == KeyCode::Enter) {
        f.editing = false;
        if (f.edit.empty() || f.edit == get_value(s.config, spec->key)) return f.edit.clear(), true;
        if (const std::string err = set_value(s.config, spec->key, f.edit); !err.empty())
            s.message = err;
        else
            f.dirty = true, s.message.clear();
        return f.edit.clear(), true;
    }
    const bool digit = key.code == KeyCode::Char && ((key.ch >= '0' && key.ch <= '9') || key.ch == '.');
    if (digit && f.edit.size() < 8) f.edit += key.ch;
    return true;
}

// A digit on a Number row starts typing; Enter starts it from the value that is there
bool starts_number_edit(UiState& s, Key key) {
    const SettingSpec* spec = focused_spec(s);
    if (!spec || spec->kind != Kind::Number) return false;
    const bool digit = key.code == KeyCode::Char && key.ch >= '0' && key.ch <= '9';
    if (!digit && key.code != KeyCode::Enter) return false;
    s.settings.editing = true;
    s.settings.edit = digit ? std::string(1, key.ch) : get_value(s.config, spec->key);
    return true;
}

bool handle_settings(UiState& s, Key key, Action& out) {
    SettingsForm& f = s.settings;
    if (f.editing) return edit_number(s, key);
    if (starts_number_edit(s, key)) return true;
    if (is_char(key, 'v')) return s.show_api_key = !s.show_api_key, true;
    const size_t groups = setting_groups().size();
    if (key.code == KeyCode::Tab) return f.group = (f.group + 1) % groups, f.row = 0, true;
    if (key.code == KeyCode::BackTab) return f.group = (f.group + groups - 1) % groups, f.row = 0, true;
    if (is_move(key)) {
        int row = (int)f.row;
        move_cursor(row, key, (int)group_rows(f.group).size());
        return f.row = (size_t)row, true;
    }
    if (key.code == KeyCode::Right || key.code == KeyCode::Left)
        return settings_change(s, key.code == KeyCode::Right ? 1 : -1);
    if (is_char(key, ' ')) return settings_change(s, 1);
    if (is_char(key, 's')) return out = act(ActionKind::SaveConfig), true;
    if (is_char(key, 'z')) return out = act(ActionKind::ApplyRecommendation), true;
    if (is_char(key, 'r')) {
        if (!s.local) return s.message = tr("msg_remote_readonly"), true;
        return out = ask_for(s, Ask::Restart, ""), true;
    }
    return false;
}

}  // namespace

bool handle_page(UiState& s, Key key, Action& out) {
    switch (s.tab) {
        case Tab::Start:
            return handle_start(s, key, out);
        case Tab::Models:
            return handle_models(s, key, out);
        case Tab::Agents:
            return handle_agents(s, key, out);
        case Tab::Settings:
            return handle_settings(s, key, out);
    }
    return false;
}

Action handle_models_search(UiState& s, Key key) {
    models_list_key(s, key);
    return {};
}

Action switch_key(UiState& s) {
    if (s.local && s.tab == Tab::Agents) {
        if (const ModelCard* c = suggest_model(s)) return ask_for(s, Ask::SwitchModel, c->id);
    }
    s.tab = Tab::Models, s.message.clear();
    return {};
}

}  // namespace tona::client
