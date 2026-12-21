// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// State of the control centre (tona) and what its keys do. No terminal in here: `handle_key` takes a key and the state
// and returns what the program has to do (an Action); the views (view_*.cpp) turn the state into lines of text. Both
// are tested without a terminal.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "client/commands/doctor.h"
#include "client/offer.h"
#include "client/settings.h"
#include "client/views/languages.h"
#include "client/views/server_view.h"
#include "core/plan.h"
#include "core/ui/model_list.h"

namespace tona::client {

enum class Tab { Start, Models, Agents, Settings };

enum class KeyCode {
    None,
    Char,
    Up,
    Down,
    Left,
    Right,
    PageUp,
    PageDown,
    Home,
    End,
    Enter,
    Esc,
    Backspace,
    Tab,
    BackTab
};
struct Key {
    KeyCode code = KeyCode::None;
    char ch = 0;  // KeyCode::Char: one byte (UTF-8 text arrives byte by byte and is put together by the text field)
    bool operator==(const Key&) const = default;
};
// Bytes read from the terminal to keys (escape sequences for arrows, \r and \n as Enter, DEL and ^H as Backspace)
std::vector<Key> parse_keys(const std::string& bytes);

// Cross-platform mirror of Win32 KEY_EVENT_RECORD fields for non-blocking console input translation and unit tests.
struct WinKeyEvent {
    bool key_down = false;
    uint16_t repeat_count = 1;
    uint16_t vk = 0;
    uint16_t unicode_char = 0;
    uint32_t control_state = 0;
};
// Translates one Windows console key event to UTF-8 / ANSI bytes for parse_keys(); tracks UTF-16 high surrogates.
std::string win_key_event_to_bytes(const WinKeyEvent& ev, uint16_t& high_surrogate);

enum class Modal { None, Help, Close, Confirm, Policy };

// What a Confirm dialog asks for
// Recommendation: the five values of key z, before they are filled in. LeaveSettings: a key that leaves the page while
// the settings are not saved.
enum class Ask { None, SwitchModel, Restart, Update, Remove, StopServer, Download, Recommendation, LeaveSettings };

enum class ActionKind {
    None,
    Quit,          // leave the centre, the server keeps running
    QuitAndStop,   // leave and stop the server
    SwitchModel,   // arg: model id (also "back to the previous one" while loading)
    Download,      // arg: model id
    FetchPolicy,   // arg: model id; fetch the live use-policy text for the dialog
    AcceptPolicy,  // arg: model id; the user read the use policy and accepted it: record, then download
    Remove,        // arg: model id
    StartServer,
    StartOnFreePort,
    RestartServer,
    ToggleLog,
    UpdateKey,  // arg: "u", "c" or "r" (rollback), as the updater's keys
    SaveConfig,
    ApplyRecommendation,
    LaunchAgent,   // starts the agent chosen on the Agents page (the program exits into it)
    RunInstaller,  // tona setup (empty page: "choose a model")
    DownloadRecommended,
    ProjectChanged,  // the project folder changed: look at its languages
    StopServer
};

struct Action {
    ActionKind kind = ActionKind::None;
    std::string arg;
};

// One row of the model list
struct ModelRow {
    enum class Section { Installed, ToDownload, Coming } section = Section::Installed;
    const ModelCard* card = nullptr;
    bool loaded = false;  // the server runs it
};

struct ModelFilter {
    size_t task = 0;      // index into the tasks, 0 = every task
    size_t language = 0;  // index into the languages of the cards, 0 = any
    bool fits_only = true;
};

struct AgentForm {
    enum Field { Agent, Project, Model, Tools, Effort, FieldCount };
    int field = Agent;
    int agent = 0;        // alphabetical: 0 claude, 1 junie, 2 opencode, 3 pi
    std::string project;  // the project field takes text while it has the focus; digits and q do not switch tabs then
    bool all_tools = true;
    int effort = 1;  // 0 short (low), 1 medium, 2 long (high)
    // Which of the four programs are on PATH, as the program last looked (it looks again before each key on this page)
    std::array<bool, 4> installed{true, true, true, true};
};

struct SettingsForm {
    size_t group = 0;
    size_t row = 0;
    bool dirty = false;  // changed and not written yet
    // A number being typed (port, limits): digits start it, Enter sets it, Esc drops it
    bool editing = false;
    std::string edit;
    // What this session did with the file: nothing, saved (the server still runs the old values), or saved and applied
    // by a restart. The page says "saved" only for the middle state.
    enum class Saved { Not, Saved, Applied } saved = Saved::Not;
};

// What the updater reports, in the terms the Start page needs (engine/update/updater.h has the full view)
struct UpdateInfo {
    bool enabled = false;  // a release installation; a checkout updates with git
    bool checks_on = false;
    bool checking = false, downloading = false, available = false, security = false, failed = false;
    bool switching = false;  // the new version is being started: the server is down on purpose
    double fraction = 0;     // download
    std::string version, message;
    std::string changelog;  // text of the release notes, shown in the dialog before installing
    double download_mb = 0;
};

struct LaunchEntry {
    std::string agent, project, model;
    long long time = 0;
};

// The live text of a use policy for its dialog, fetched in the background when the dialog opens
struct PolicyView {
    enum class State { Loading, Ready, Failed } state = State::Loading;
    std::string text, sha256;  // normalized live text and its hash
    bool changed = false;      // the hash differs from the one in the offer data (read on ModelCard::policy_read)
};

struct UiState {
    // Largest members first: the distribution clang-tidy (clang-analyzer-optin.performance.Padding) rejects padding
    // between a bool or int and a string
    double ram_total_gb = 0,
           vram_total_gb = 0;  // the budget of install::budget_of: GiB, a Mac's working set as graphics
    long long now = 0;         // epoch seconds of this frame (the views never read the clock)

    // Data, replaced by the program on every frame
    std::vector<double> rates;          // decode rate per poll, newest last
    std::vector<std::string> projects;  // project names seen, for the per-project view of Start
    std::vector<std::string> log;
    std::string log_source;  // where the log comes from ("" = unknown); the title of the log view names it
    std::vector<install::ModelInfo> catalog;
    std::vector<LanguageShare> languages;  // of the project of the Agents page
    std::vector<LaunchEntry> launches;
    std::vector<Check> checks;  // what tona doctor found, for the "server not running" page

    // Cursors and forms
    ModelFilter filter;
    SettingsForm settings;
    std::string ask_arg;       // model id of a switch or removal
    std::string message;       // the line above the keys
    std::string message_seen;  // the message `message_since` counts from
    long long message_since = 0;
    std::string loaded_id;       // catalog id of the model the server runs ("" if unknown)
    std::string job;             // a long action runs ("download ...")
    std::string switching_from;  // model id before a switch that is still loading ("" when none)
    std::string switching_to;
    std::string launch_command;  // shown on the Agents page; set by the reducer
    std::string api_url = "http://127.0.0.1:8662";
    std::string api_key;  // trimmed engine API key, empty when absent or off
    AgentForm agents;
    Offer offer;
    PolicyView policy;              // what the dialog shows: the live text of the publisher's page
    install::list::ListState list;  // the Models page: sort, search, the cursor by model id
    UpdateInfo update;
    ServerView server;
    Config config;
    Tab tab = Tab::Start;
    Modal modal = Modal::None;
    Ask ask = Ask::None;
    Key pending_key;                // LeaveSettings: the key that was held back, played again once it is settled
    Recommendation recommendation;  // Recommendation: what key z proposes, for "Enter" to fill in
    int modal_cursor = 0;
    int policy_scroll = 0;  // first line shown in the use-policy dialog
    int project_view = 0;   // 0 all, else projects[project_view - 1]
    int free_port = 0;      // a port nobody holds, for "start on a free port"
    int width = 80, height = 24;
    int start_cursor = 0;
    bool remember_choice = false;  // Close dialog: do not ask again
    bool show_log = false;
    bool show_api_key = false;  // toggled with [k] on Agents and Settings pages
    bool restarting = false;    // the job restarts the server (restart, switching the model): it is down on purpose
    bool local = true;          // false when watching a remote server (--url http://<remote>)
    bool ended_without_stop = false;  // background server: the pid file is there, its process is gone
    bool has_log = true;              // false when the log file of the background server is missing or empty
};

// The error the last start ended with, from the "Last start" check; "" when there is none. With one, the port is not
// the problem: the down page offers no other port then.
std::string last_start_error(const UiState& s);

// True when the "Port" check found another program on the configured port (the same finding as `tona doctor`)
bool port_busy(const UiState& s);

// The rows of the "What you can do" list of the down page, top to bottom. The first row starts the server on the
// configured port; the row for another port is there only when that port is taken and a free one is known.
std::vector<ActionKind> down_actions(const UiState& s);

// Formatted API key line value for Agents and Settings pages (masked unless show_api_key is true)
std::string api_key_display(const UiState& s);

// The rows of the Models page for the current filter, in section order
std::vector<ModelRow> model_rows(const UiState& s);
// The models as items of the shared list, one per row, in the order of `rows`
install::list::ListInput model_list_input(const UiState& s, const std::vector<ModelRow>& rows);
// Columns from which the Models page shows the detail pane beside the list
constexpr int kModelsPaneFrom = 110;
// Columns and rows of the list for the size of the terminal (the keys need them to keep the cursor in view)
int models_list_width(const UiState& s);
int models_list_rows(const UiState& s);
// The two lines under the detail line at 80 columns: weaker at and speed, licence (none for a model that is coming)
std::vector<std::string> model_extra_lines(const ModelCard& c);
// The card of the cursor row, or nullptr
const ModelRow* selected_model(const UiState& s, const std::vector<ModelRow>& rows);
// How the model sits on this machine: the one answer the row ("needs 96 GB"), the filter "fits this PC" and the switch
// dialog all use
install::list::Fit model_fit(const UiState& s, const ModelCard& c);
// "needs 96 GB": the memory of the next size up that holds a model that is too large for this machine
std::string model_needs_text(const UiState& s, const ModelCard& c);
// Names of the tasks and languages the filter cycles through
std::vector<std::string> filter_languages(const UiState& s);
// A better installed model for the languages of the project than the loaded one, or nullptr (suggestion only)
const ModelCard* suggest_model(const UiState& s);
// True when the model is installed (verified) according to the catalog
bool is_installed(const UiState& s, const ModelCard& c);
// Name of the loaded model for the status line ("Coder"), or the file stem
std::string loaded_name(const UiState& s);
// The conversations that would be cut by a restart or a switch
std::vector<Conversation> running_conversations(const UiState& s);

// The command `tona <agent> <dir>` that Enter on the Agents page runs, and its environment words (TONA_TOOLS, ...)
std::string agent_name(int agent);
std::string agent_label(int agent);  // "Claude Code", "Junie", "OpenCode", "Pi"
bool agent_supports_tools(int agent);
bool agent_supports_effort(int agent);
// First installed agent on PATH in alphabetical order (claude, junie, opencode, pi), or 0 when none is found
// A message ends after this many seconds. About 200 characters (the two rows the page gives it) at a reading speed of
// 20 characters a second
inline constexpr long long kMessageSeconds = 10;
// Drops a message that has been on the screen for kMessageSeconds; `s.now` is the clock of the frame
void age_message(UiState& s);
int default_agent();
// The agent on the Agents page is on PATH; the page says so and Enter does not leave the center for it when it is not
bool agent_is_installed(const UiState& s);
int default_agent(const std::function<bool(const std::string&)>& has_bin);
std::string agent_command(const UiState& s);

// Applies a key; returns what the program has to do
Action handle_key(UiState& s, Key key);

// True while a text field has the focus: the keys 1-4, q and ? are text there, not commands
bool in_text_field(const UiState& s);
// No model on the disk: the first-start page
bool nothing_installed(const UiState& s);
// Bytes of a stopped download of this model on the disk; 0 when there are none or the model is complete
uint64_t partial_bytes_of(const UiState& s, const std::string& id);
// The model "Download the recommendation" takes on the first start: the download that stopped half-way, else the
// setup's pick for this machine, else the first model that fits; null when nothing is on offer
const ModelCard* recommended_card(const UiState& s);

// A planned restart runs (restart, switching the model, the update): a server that does not answer is going to
inline bool restarting(const UiState& s) { return s.restarting || s.update.switching; }
// Groups of the Settings page (text keys, in order) and the specs of one group
std::vector<std::string> setting_groups();
std::vector<const SettingSpec*> group_rows(size_t group);
// Entries of the Close dialog, in the order shown: 0 keep the server, 1 stop it too, 2 cancel
std::vector<int> close_options(const UiState& s);

}  // namespace tona::client
