// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/views/ui.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <set>

#include "client/views/term.h"
#include "client/views/text.h"
#include "core/catalog.h"
#include "core/flow.h"
#include "core/sys.h"
#include "offer/offer.h"

namespace tona::client {

bool is_installed(const UiState& s, const ModelCard& c) {
    if (c.coming || c.id.empty()) return false;
    if (c.id == s.loaded_id) return true;  // the server runs it: it is on the disk, whatever the verification mark says
    for (const install::ModelInfo& m : s.catalog)
        if (m.id == c.id) return m.present;
    return false;
}

std::vector<std::string> filter_languages(const UiState& s) {
    std::set<std::string> all;
    for (const ModelCard& c : s.offer.cards)
        for (const std::string& l : c.strong) all.insert(l);
    std::vector<std::string> out{""};  // "" = any language
    out.insert(out.end(), all.begin(), all.end());
    return out;
}

namespace {

bool passes_filter(const UiState& s, const ModelCard& c, const std::vector<std::string>& languages) {
    if (s.filter.task > 0 && s.filter.task <= s.offer.tasks.size()) {
        const std::string& task = s.offer.tasks[s.filter.task - 1].id;
        if (std::find(c.tasks.begin(), c.tasks.end(), task) == c.tasks.end()) return false;
    }
    if (!c.coming && s.filter.language > 0 && s.filter.language < languages.size() &&
        !card_strong_in(c, languages[s.filter.language]))
        return false;
    return c.coming || !s.filter.fits_only || model_fit(s, c) != install::list::Fit::TooLarge;
}

}  // namespace

// Rule of thumb, not a measurement (install::list::fit_for): the filter must not list what the row calls too large
install::list::Fit model_fit(const UiState& s, const ModelCard& c) {
    if (c.coming) return install::list::Fit::Vram;
    // The size setup judges by: the model with its drafter (`install::model_fit`), which `size_gb` already is
    const install::HwBudget budget{s.vram_total_gb, s.ram_total_gb, s.offer.fits_by_class,
                                   s.vram_total_gb > 0 || s.ram_total_gb <= 0};
    return install::fit_of_size(c.size_gb, budget);
}

std::vector<ModelRow> model_rows(const UiState& s) {
    const std::vector<std::string> languages = filter_languages(s);
    std::vector<ModelRow> rows;
    for (const ModelCard& c : s.offer.cards) {
        if (!passes_filter(s, c, languages)) continue;
        ModelRow r;
        r.card = &c;
        r.loaded = !c.id.empty() && c.id == s.loaded_id;
        r.section = c.coming             ? ModelRow::Section::Coming
                    : is_installed(s, c) ? ModelRow::Section::Installed
                                         : ModelRow::Section::ToDownload;
        rows.push_back(r);
    }
    std::stable_sort(rows.begin(), rows.end(), [](const ModelRow& a, const ModelRow& b) {
        return a.section != b.section ? a.section < b.section : a.loaded > b.loaded;
    });
    return rows;
}

const ModelRow* selected_model(const UiState& s, const std::vector<ModelRow>& rows) {
    if (rows.empty()) return nullptr;
    const install::list::ListInput in = model_list_input(s, rows);
    // Only a row the search shows can be under the cursor: a search without a match leaves no row for a key to act on
    const std::vector<int> shown = install::list::order(in, s.list);
    for (const int i : shown)
        if (in.items[(size_t)i].id == s.list.cursor_id) return &rows[(size_t)i];
    return shown.empty() ? nullptr : &rows[(size_t)shown.front()];
}

const ModelCard* suggest_model(const UiState& s) {
    if (s.languages.empty() || s.loaded_id.empty()) return nullptr;
    const std::string& language = s.languages.front().language;
    const ModelCard* loaded = s.offer.find(s.loaded_id);
    if (!loaded || card_strong_in(*loaded, language)) return nullptr;
    for (const ModelCard& c : s.offer.cards)
        if (c.id != s.loaded_id && is_installed(s, c) && card_strong_in(c, language)) return &c;
    return nullptr;
}

std::string loaded_name(const UiState& s) {
    if (const ModelCard* c = s.offer.find(s.loaded_id)) return c->name;
    return s.server.model_file.empty() ? std::string() : model_stem(s.server.model_file);
}

std::vector<Conversation> running_conversations(const UiState& s) {
    std::vector<Conversation> out;
    for (const Conversation& c : s.server.running)
        if (c.state != "waiting") out.push_back(c);
    return out;
}

std::string agent_name(int agent) {
    static const char* names[] = {"claude", "junie", "opencode", "pi"};
    return names[std::clamp(agent, 0, 3)];
}

std::string agent_label(int agent) {
    static const char* labels[] = {"Claude Code", "Junie", "OpenCode", "Pi"};
    return labels[std::clamp(agent, 0, 3)];
}

bool agent_supports_tools(int agent) {
    const std::string name = agent_name(agent);
    return name == "claude" || name == "opencode";
}

bool agent_supports_effort(int agent) {
    const std::string name = agent_name(agent);
    return name == "claude" || name == "pi";
}

int default_agent(const std::function<bool(const std::string&)>& has_bin) {
    for (int i = 0; i < 4; i++)
        if (has_bin(agent_name(i))) return i;
    return 0;
}

void age_message(UiState& s) {
    if (s.message != s.message_seen)
        s.message_seen = s.message, s.message_since = s.now;
    else if (!s.message.empty() && s.now - s.message_since >= kMessageSeconds)
        s.message.clear(), s.message_seen.clear();
}

bool agent_is_installed(const UiState& s) {
    return s.agents.installed[static_cast<size_t>(std::clamp(s.agents.agent, 0, 3))];
}

int default_agent() {
    return default_agent([](const std::string& name) { return install::which(name).has_value(); });
}

std::string api_key_display(const UiState& s) {
    if (s.local && !s.config.s.api_key) return "off";
    if (s.api_key.empty()) return "(not set)";
    if (s.show_api_key) return s.api_key + "  [v] hide";
    const std::string masked =
        s.api_key.size() <= 8 ? "****" : s.api_key.substr(0, 4) + "..." + s.api_key.substr(s.api_key.size() - 4);
    return masked + "  [v] show";
}

namespace {

// ~ for the home folder, quotes for a path with spaces
std::string shown_path(const std::string& path) {
    std::string p = path;
    if (const char* home = std::getenv("HOME");
        home && *home && p.starts_with(home) && (p.size() == strlen(home) || p[strlen(home)] == '/'))
        p = "~" + p.substr(strlen(home));
    return !p.contains(' ') ? p : "\"" + p + "\"";
}

}  // namespace

std::string agent_command(const UiState& s) {
    const AgentForm& f = s.agents;
    std::string cmd;
    if (!f.all_tools && agent_supports_tools(f.agent)) cmd += "TONA_TOOLS=lean ";
    if (f.effort != 1 && agent_supports_effort(f.agent))
        cmd += std::string("TONA_EFFORT=") + (f.effort == 0 ? "low" : "high") + " ";
    cmd += "tona " + agent_name(f.agent);
    if (!f.project.empty()) cmd += " " + shown_path(f.project);
    return cmd;
}

bool in_text_field(const UiState& s) {
    return (s.tab == Tab::Agents && s.agents.field == AgentForm::Project) || (s.tab == Tab::Models && s.list.typing);
}

uint64_t partial_bytes_of(const UiState& s, const std::string& id) {
    for (const install::ModelInfo& m : s.catalog)
        if (m.id == id && m.kind == "model" && !m.present) return m.partial_bytes;
    return 0;
}

namespace {

// The model of a stopped download that has the most bytes on the disk; it is the user's own choice, fit or not
const ModelCard* stopped_download(const UiState& s) {
    const ModelCard* best = nullptr;
    uint64_t most = 0;
    for (const ModelCard& c : s.offer.cards)
        if (!c.coming && partial_bytes_of(s, c.id) > most) best = &c, most = partial_bytes_of(s, c.id);
    return best;
}

// Whether setup could pick this model for this machine: not audio and, once the memory is known, not too large
bool pickable(const UiState& s, const ModelCard& c) {
    if (c.coming || c.id.empty() || install::is_audio_model(c.id)) return false;
    const bool known = s.ram_total_gb > 0 || s.vram_total_gb > 0;  // before the memory is read nothing is judged
    return !known || model_fit(s, c) != install::list::Fit::TooLarge;
}

bool recommended_for_task(const ModelCard& c, const std::string& task) {
    return std::ranges::find(c.recommended_for, task) != c.recommended_for.end();
}

}  // namespace

const ModelCard* recommended_card(const UiState& s) {
    if (const ModelCard* partial = stopped_download(s)) return partial;
    const ModelCard* first = nullptr;
    const ModelCard* other = nullptr;  // recommended for a task after the first
    for (const ModelCard& c : s.offer.cards) {
        if (!pickable(s, c)) continue;
        if (!s.offer.tasks.empty() && recommended_for_task(c, s.offer.tasks.front().id)) return &c;
        if (!c.recommended_for.empty() && !other) other = &c;
        if (!first) first = &c;
    }
    return other ? other : first;
}

bool nothing_installed(const UiState& s) {
    if (!s.local || s.catalog.empty() || !s.loaded_id.empty()) return false;  // remote, unread catalog, or a model runs
    return std::none_of(s.catalog.begin(), s.catalog.end(),
                        [](const install::ModelInfo& m) { return m.kind == "model" && m.present; });
}

std::vector<std::string> setting_groups() {
    std::vector<std::string> groups;
    for (const SettingSpec& spec : setting_specs())
        if (std::find(groups.begin(), groups.end(), spec.group) == groups.end()) groups.push_back(spec.group);
    return groups;
}

std::vector<const SettingSpec*> group_rows(size_t group) {
    const std::vector<std::string> groups = setting_groups();
    std::vector<const SettingSpec*> rows;
    for (const SettingSpec& spec : setting_specs())
        if (group < groups.size() && spec.group == groups[group]) rows.push_back(&spec);
    return rows;
}

std::string last_start_error(const UiState& s) {
    for (const Check& c : s.checks)
        if (c.name == "last_start" && !c.ok) return c.detail;
    return {};
}

bool port_busy(const UiState& s) {
    return std::ranges::any_of(s.checks, [](const Check& c) { return c.name == "port" && !c.ok; });
}

std::vector<ActionKind> down_actions(const UiState& s) {
    std::vector<ActionKind> rows{ActionKind::StartServer};
    if (port_busy(s) && s.free_port > 0) rows.push_back(ActionKind::StartOnFreePort);
    rows.push_back(ActionKind::ToggleLog);
    return rows;
}

std::vector<int> close_options(const UiState& s) {
    // Without a running conversation nothing is lost by stopping: that choice comes first
    return running_conversations(s).empty() ? std::vector<int>{1, 0, 2} : std::vector<int>{0, 1, 2};
}

}  // namespace tona::client
