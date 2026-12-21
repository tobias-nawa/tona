// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The pages of the centre as text: 80 x 24 exactly, the words of the design, NO_COLOR, the states, the
// feed from a recorded-shape /status document. TONA_DUMP_SCREENS=1 prints every page (for the review of the design).
#include <cstdlib>
#include <iostream>
#include <regex>
#include <set>

#include "client/feed.h"
#include "client/tests/client_testkit.h"
#include "client/tests/client_viewkit.h"
#include "client/views/screen.h"
#include "client/views/term.h"
#include "offer/offer.h"
#include "testing/list_testkit.h"

using namespace tona::client;
using namespace tona::test;
namespace top = tona::top;

namespace {

std::string g_data;

UiState state(const char* status) { return test_state(status, g_data); }

// A text key that shows up raw means a missing translation (tr returns the key for an unknown key)
void expect_no_raw_keys(const std::string& text) {
    std::set<std::string> prefixes;
    for (size_t i = 0; i < text_count(); i++) {
        const std::string key = text_key(i);
        prefixes.insert(key.substr(0, key.find('_')) + "_");
        EXPECT(!has(text, " " + key + " ") && !has(text, " " + key + "\n"));
    }
    static const std::regex word("\\b[a-z]+_[a-z0-9_]+\\b");
    for (std::sregex_iterator it(text.begin(), text.end(), word), end; it != end; ++it) {
        const std::string w = it->str();
        EXPECT(!prefixes.contains(w.substr(0, w.find('_') + 1)) || w == "ram_gb" || w == "vram_gb");
    }
}

// Apple silicon: no graphics memory row, one shared row with the model's GPU share as Tona's; an unreadable graphics
// memory elsewhere: no row rather than "-0.0 of -0 GB"
void test_start_page_memory_without_vram() {
    UiState s = state("status-decode.json");
    s.server.mem = {.vram_used = -1,
                    .vram_total = -1,
                    .ram_total = 34.4e9,
                    .ram_available = 9e9,
                    .ram_tona = 0,
                    .unified = true,
                    .tona_gpu = 21e9};
    std::string t = plain(render(s));
    EXPECT(!has(t, "VRAM") && has(t, "Shared") && has(t, "tona 21 · other 4 · free 9 GB"));
    s.server.mem.unified = false;
    t = plain(render(s));
    EXPECT(!has(t, "VRAM") && !has(t, "-0") && has(t, "RAM"));
}

void expect_all(const std::string& text, std::initializer_list<const char*> parts) {
    for (const char* p : parts) EXPECT(has(text, p));
}

void test_start_page() {
    UiState s = state("status-decode.json");
    s.loaded_id = "ornith-1.5-35b-a3b";
    const Lines lines = render(s);
    expect_fits(lines, 80, 24);
    const std::string t = plain(lines);
    EXPECT(has(lines[1], "────") && has(lines[22], "────"));
    expect_all(t, {"● running · Ornith", "Active", "avg 116 tok/s", "pi", "api-core", "writing", "116 tok/s"});
    expect_all(t, {"opencode", "reading", "42% · 2,897 tok/s", "junie", "docs", "waiting"});
    expect_all(t, {"Memory", "priority balanced", "VRAM", "14.2 / 16 GB", "RAM", "tona 22 · other 14 · free 28 GB"});
    expect_all(t, {"Slots", "2 / 4 active", "Recent", "claude", "1,840 tokens · 114 tok/s", "612 tokens · 121 tok/s"});
    expect_all(t, {"█", "▒", "░"});
    for (const char* gone : {"Write rate, 2 min", "42 %", "Tona "}) EXPECT(!has(t, gone));
    s.update.enabled = true, s.update.available = true, s.update.version = "0.3.1";
    const std::string page = plain(render(s));
    EXPECT(has(page, "Update 0.3.1 ready, signed. Key u, asks first."));  // one plain line, no hints block
    EXPECT(!has(page, "Hints") && !has(page, "You are working"));
    dump("start", lines);
}

void test_start_variants() {
    UiState s = state("status-loading.json");
    const std::string loading = plain(render(s));
    EXPECT(has(loading, "Loading") && has(loading, "Fill the expert slots") && has(loading, "60%"));
    EXPECT(has(loading, "▸ loading 80%"));
    s = state("status-idle.json");
    EXPECT(has(plain(render(s)), "Nothing is running."));
    s = state("status-decode.json");
    s.project_view = 1;  // only the project "api-core"
    const std::string one = plain(render(s));
    EXPECT(has(one, "Active · api-core") && !has(one, "opencode") && has(one, "pi"));
    s.project_view = 0, s.show_log = true, s.log = {"line one of the log", "line two"};
    const std::string log = plain(render(s));
    EXPECT(has(log, "line two") && has(log, tr("sec_log")));
    expect_fits(render(s), 80, 24);
}

// The Models page lists a task without a model under "Coming to Tona" and keeps it when that task is the filter
void test_coming_task_rows() {
    const tona::offer::ScopedTaskFixture fixture(tona::test::tasks_with_a_coming_one());  // none is coming in the data
    UiState s = state("status-decode.json");
    s.offer = build_offer(nullptr);
    s.tab = Tab::Models;
    const auto sp = std::ranges::find(s.offer.tasks, "speech", &Task::id);
    EXPECT(sp != s.offer.tasks.end() && sp->coming);
    s.filter.task = (size_t)(sp - s.offer.tasks.begin()) + 1;
    s.list.cursor_id.clear();
    const std::string t = plain(render(s));
    EXPECT(has(t, "Speech") && !has(t, "no model built in"));  // the same long note on every row said nothing
}

void test_models_page() {
    UiState s = state("status-decode.json");
    s.tab = Tab::Models;
    s.list.cursor_id = "ornith-1.5-35b-a3b";
    Lines lines = render(s);
    expect_fits(lines, 80, 24);
    const std::string t = plain(lines);
    EXPECT(has(t, "Model") && has(t, "Quality") && has(t, "This PC") && has(t, "Size") && has(t, "Status"));
    EXPECT(has(t, "3 of 4") && has(t, "active") && has(t, "installed") && !has(t, "measured"));
    EXPECT(has(t, "Qwen3.8 27B") && has(t, "vendor says strong, being built in") == false);
    EXPECT(has(t, "Ornith  Good for Rust, Go") && !has(t, "Weaker at"));
    EXPECT(has(t, "MIT"));
    EXPECT(has(t, "Enter switches to Ornith. Tona asks first, 2 conversations are running."));
    s.switching_from = "coder-iq1_m", s.switching_to = "ornith-1.5-35b-a3b";
    s.server = parse_status(nlohmann::json::parse(read_text(g_data + "/status-loading.json")), true, "");
    EXPECT(has(plain(render(s)), "Ornith is loading, 80%") && has(plain(render(s)), "Esc loads Coder again"));
    dump("models", lines);
}

void test_agents_and_settings_pages() {
    UiState s = state("status-decode.json");
    s.tab = Tab::Agents;
    Lines lines = render(s);
    expect_fits(lines, 80, 24);
    std::string t = plain(lines);
    EXPECT(has(t, "(•) Claude Code") && has(t, "found: Rust 81%, Shell 12%"));
    EXPECT(has(t, "Suggestion: Ornith suits Rust better.") && has(t, "key w"));
    EXPECT(has(t, "Command: tona claude ~/projects/sensor-daemon"));
    EXPECT(!has(t, "Tona never switches") && !has(t, "Enter starts."));
    EXPECT(has(t, "A switch would cut the 2 running conversations."));
    EXPECT(has(t, "Started recently") && has(t, "17 min ago"));
    s.agents.field = AgentForm::Project;
    expect_fits(render(s), 80, 24);
    s.agents.project.clear();
    expect_fits(render(s), 80, 24);
    dump("agents", lines);
    s.tab = Tab::Settings;
    s.config.s.ram_gb = 40;
    lines = render(s);
    expect_fits(lines, 80, 24);
    t = plain(lines);
    EXPECT(has(t, "Memory, priority") && has(t, "(•) I work on it") && has(t, "( ) server"));
    EXPECT(has(t, "When it is tight") && has(t, "◀ 40 GB ▶"));
    EXPECT(has(t, "Applies after a restart. Now: key r, asks first."));
    EXPECT(has(t, "tona config set use desktop"));
    s.settings.dirty = true;
    EXPECT(has(plain(render(s)), "not saved (key s)"));
    dump("settings", lines);
}

void test_states() {
    UiState s = state("status-decode.json");
    s.server = parse_status({}, false, "connection refused");
    s.checks = {{"unit", false, "failed at 08:14", "systemctl --user reset-failed tona-server"},
                {"port", false, "8662 busy", "tona config set port 8663"},
                {"models", true, "coder-iq1_m ok", ""}};
    s.free_port = 8663;
    Lines lines = render(s);
    expect_fits(lines, 80, 24);
    std::string t = plain(lines);
    EXPECT(has(t, "● not running"));
    EXPECT(has(t, "The server at http://127.0.0.1:8662 cannot be reached (connection refused).") &&
           has(t, "What Tona found out"));
    EXPECT(has(t, "warn") && has(t, "→ tona config set port 8663") && has(t, "Start on port 8663 instead"));
    EXPECT(has(t, "tona doctor"));
    dump("server-down", lines);
    // A planned restart (restart, switching the model, the update) says so instead of "cannot be reached"
    for (const bool update : {false, true}) {
        UiState r = s;
        r.restarting = !update, r.update.switching = update;
        t = plain(render(r));
        EXPECT(has(t, "▸ restarting") && has(t, "Restarting the server."));
        EXPECT(!has(t, "cannot be reached") && !has(t, "not running") && !has(t, "Load failed"));
    }
    s = state("status-decode.json");
    for (in::ModelInfo& m : s.catalog) m.present = false;  // nothing installed
    s.loaded_id.clear();
    s.server = parse_status({}, false, "");
    lines = render(s);
    expect_fits(lines, 80, 24);
    t = plain(lines);
    EXPECT(has(t, "Welcome to Tona.") && has(t, "Choose a model") && has(t, "Download the recommendation"));
    EXPECT(has(t, "Tip: Ornith (21.0 GB) is quicker to get ready"));
    dump("empty", lines);
    s = state("status-decode.json");
    s.modal = Modal::Help;
    lines = render(s);
    expect_fits(lines, 80, 24);
    EXPECT(has(plain(lines), "Everywhere") && has(plain(lines), "Words") &&
           has(plain(lines), "q asks whether the server stops too") && has(plain(lines), "tona licence <model>"));
    dump("help", lines);
}

// The use-policy step: the dialog fits the screen in every state, shows the statements, the live text and the notice
// of a changed text
void test_policy_dialog() {
    UiState s = state("status-decode.json");
    s.tab = Tab::Models;
    for (ModelCard& c : s.offer.cards)
        if (!c.id.empty()) {
            c.policy_name = "Model Acceptable Use Policy", c.policy_url = "https://example.org/policy";
            c.policy_read = "2026-11-30";
        }
    s.modal = Modal::Policy, s.ask = Ask::Download, s.ask_arg = "ornith-1.5-35b-a3b";
    Lines lines = render(s);
    expect_fits(lines, 80, 24);
    std::string t = plain(lines);
    EXPECT(has(t, "Model Acceptable Use Policy for Ornith") && has(t, "not host them") &&
           has(t, "Fetching the policy"));
    s.policy = {PolicyView::State::Failed, "", "", false};
    EXPECT(has(plain(render(s)), "cannot be fetched"));
    s.policy = {PolicyView::State::Ready, "You agree not to misuse the model.", "ab", true};
    lines = render(s);
    expect_fits(lines, 80, 24);
    t = plain(lines);
    EXPECT(has(t, "You agree not to misuse the model.") && has(t, "changed since 2026-11-30") && has(t, "lines 1 to "));
    EXPECT(has(t, "Enter accept") && has(t, "Esc decline"));
    expect_no_raw_keys(t);
    dump("policy", lines);
}

void test_dialogs() {
    UiState s = state("status-decode.json");
    s.tab = Tab::Models, s.modal = Modal::Confirm, s.ask = Ask::SwitchModel, s.ask_arg = "ornith-1.5-35b-a3b";
    Lines lines = render(s);
    expect_fits(lines, 80, 24);
    std::string t = plain(lines);
    EXPECT(has(t, "Switch to Ornith?") && has(t, "These conversations are running and are cut:"));
    EXPECT(has(t, "pi") && has(t, "opencode") && has(t, "Esc cancel"));
    dump("switch", lines);
    s.server.running.clear();
    EXPECT(has(plain(render(s)), "No conversation is running."));
    s.modal = Modal::Close, s.ask = Ask::None, s.modal_cursor = 0;
    s = state("status-decode.json");
    s.modal = Modal::Close;
    lines = render(s);
    expect_fits(lines, 80, 24);
    t = plain(lines);
    EXPECT(has(t, "Close the center") && has(t, "Close the center only, the server keeps running"));
    EXPECT(has(t, "2 running conversations are cut") && has(t, "main memory.") && has(t, "in use now"));
    EXPECT(has(t, "[ ] Remember my choice and do not ask again"));
    dump("close", lines);
    s = state("status-decode.json");
    s.modal = Modal::Confirm, s.ask = Ask::Update, s.update.version = "0.4.0", s.update.download_mb = 41.5;
    s.update.changelog = "first\nsecond\x1b[2Jevil";
    t = plain(render(s));
    EXPECT(has(t, "Install update 0.4.0?") && has(t, "41.5 MB, signed.") && has(t, "first") && has(t, "second"));
    EXPECT(!has(t, "\x1b[2J"));  // release notes never reach the terminal with an escape character
}

// The download dialog names the licence, the link to its text and the condition before anything is fetched
void test_download_dialog_shows_the_licence() {
    UiState s = state("status-decode.json");
    s.offer.cards[1].license_name = "Qwen Community License 1.0";
    s.offer.cards[1].license_url = "https://example.org/LICENSE";
    s.offer.cards[1].license_note =
        "Free for your own use; a coding assistant sold as a product needs its own licence.";
    s.tab = Tab::Models, s.modal = Modal::Confirm, s.ask = Ask::Download, s.ask_arg = s.offer.cards[1].id;
    const Lines lines = render(s);
    expect_fits(lines, 80, 24);
    const std::string t = plain(lines);
    EXPECT(has(t, "Download Ornith?") && has(t, "License") && has(t, "Qwen Community License 1.0"));
    EXPECT(has(t, "https://example.org/LICENSE") && has(t, "Condition") && has(t, "needs its own licence."));
    // a download cuts nothing: none of the lines of the other dialogs
    EXPECT(!has(t, "are running and are cut") && !has(t, "No conversation is running."));
}

// A card without a licence line (not in the offer data) and one without a condition: the dialog shows what there is
void test_download_dialog_without_licence_or_condition() {
    UiState s = state("status-decode.json");
    s.tab = Tab::Models, s.modal = Modal::Confirm, s.ask = Ask::Download, s.ask_arg = s.offer.cards[1].id;
    std::string t = plain(render(s));
    EXPECT(has(t, "Download Ornith?") && !has(t, "Condition") &&
           !has(t, "https://"));  // the page behind has a "Licence" row too
    s.offer.cards[1].license_name = "MIT", s.offer.cards[1].license_url = "https://example.org/LICENSE";
    t = plain(render(s));
    EXPECT(has(t, "MIT") && has(t, "https://example.org/LICENSE") && !has(t, "Condition"));
}

// The update dialog with release notes in the form CHANGELOG.md gives them (Markdown, long lines, blank lines)
void test_update_dialog_release_notes() {
    UiState s = state("status-decode.json");
    s.modal = Modal::Confirm, s.ask = Ask::Update, s.update.version = "0.4.0", s.update.download_mb = 41.5;
    s.update.changelog = read_text(g_data + "/release-notes.md");
    const Lines lines = render(s);
    expect_fits(lines, 80, 24);
    const std::string t = plain(lines);
    EXPECT(has(t, "### Added") && has(t, "`tona`, the control centre"));
    // The long first item is wrapped, not cut at the border: its last words are on screen
    EXPECT(has(t, "per task and downloads it."));
    EXPECT(has(t, "…"));  // the rows beyond the eighth are marked as left out
    EXPECT(!has(t, "Fifth change"));
    s.update.changelog = "Short note.";
    EXPECT(!has(plain(render(s)), "…"));
    dump("update-notes", lines);
}

void test_too_small_and_sizes() {
    UiState s = state("status-decode.json");
    s.width = 52, s.height = 12;
    Lines lines = render(s);
    expect_fits(lines, 52, 12);
    EXPECT(has(plain(lines), "The terminal is too small.") && has(plain(lines), "at least 80 × 24") &&
           has(plain(lines), "It is 52 × 12 now."));
    s.width = 80, s.height = 23;
    EXPECT(has(plain(render(s)), "too small"));
    s.width = 120, s.height = 40;  // larger terminals are filled, not left ragged
    expect_fits(render(s), 120, 40);
    dump("too-small", lines);
}

void test_no_color() {
    UiState s = state("status-decode.json");
    s.loaded_id = "ornith-1.5-35b-a3b";
    const Lines start = render(s);
    expect_fits(start, 80, 24);
    std::string t = plain(start);
    EXPECT(has(t, "● running · Ornith") && has(t, "2,897 tok/s") && has(t, "14.2 / 16 GB"));
    EXPECT(has(t, "tona 22 · other 14 · free 28 GB"));
    for (Tab tab : {Tab::Start, Tab::Models, Tab::Agents, Tab::Settings}) {
        s.tab = tab;
        for (Modal modal : {Modal::None, Modal::Help, Modal::Close}) {
            s.modal = modal;
            const Lines lines = render(s);
            expect_fits(lines, 80, 24);
            expect_no_raw_keys(plain(lines));
        }
    }
    s.modal = Modal::None, s.tab = Tab::Models;
    t = plain(render(s));
    EXPECT(!has(t, "measured"));  // the usual basis is not repeated on every row
    // NO_COLOR and classic Windows PowerShell Blue (conhost.exe) invert selection instead of blue-on-blue
    EXPECT(use_inverted_selection(true, nullptr, nullptr, nullptr));
    EXPECT(!use_inverted_selection(true, "wt-1", nullptr, nullptr));
    EXPECT(!use_inverted_selection(true, nullptr, "vscode", nullptr));
    EXPECT(use_inverted_selection(false, nullptr, nullptr, "1"));
    EXPECT(!use_inverted_selection(false, nullptr, nullptr, nullptr));
    const std::string coloured = frame_text(start, true), bare = frame_text(start, false);
    EXPECT(has(coloured, "\x1b[3") && !has(bare, "\x1b[3") && !has(bare, "\x1b[9"));
    EXPECT(has(bare, "\x1b[1m") && has(bare, "█") && bare.contains("\x1b[0m"));
    EXPECT(strip_color("\x1b[1;31mx\x1b[0m") == "\x1b[1mx\x1b[0m");
    EXPECT(strip_color("\x1b[38;5;196mx\x1b[0m") == "x\x1b[0m");
    set_env("NO_COLOR", "1");
    EXPECT(no_color_requested());
    EXPECT(has(paint_active(" 1 Start "), "\x1b[1;7m") && !has(paint_active(" 1 Start "), "44m"));
    EXPECT(has(paint_selected("row", 5), "\x1b[7m") && !has(paint_selected("row", 5), "44m"));
    unset_env("NO_COLOR");
    EXPECT(!no_color_requested());
}

void test_feed() {
    top::Shared sh;
    sh.up = true;
    sh.status = nlohmann::json::parse(read_text(g_data + "/status-decode.json"));
    const int api = sh.project("api-core"), shop = sh.project("shop");
    sh.rate.push_back({{api, 108.f}, {shop, 10.f}});
    sh.rate.push_back({{api, 118.f}});
    UiState ui;
    fill_from_feed(ui, sh);
    EXPECT(ui.server.up && ui.server.ready && ui.server.running.size() == 3 && ui.projects.size() == 2);
    EXPECT(ui.rates.size() == 2 && ui.rates[0] == 118 && ui.rates[1] == 118);
    ui.project_view = 2;  // shop only
    fill_from_feed(ui, sh);
    EXPECT(ui.rates[0] == 10 && ui.rates[1] == 0);
    sh.up = false, sh.error = "Connection refused";
    fill_from_feed(ui, sh);
    EXPECT(!ui.server.up && ui.server.error == "Connection refused");
}

void test_server_view() {
    const ServerView v = parse_status(nlohmann::json::parse(read_text(g_data + "/status-decode.json")), true, "");
    EXPECT(v.ready && v.conversation_count() == 2 && v.running.size() == 3 && v.slots == 4 && v.queue == 1);
    EXPECT(v.running[0].agent == "pi" && v.running[0].state == "decode" && v.running[0].tok_s == 116);
    EXPECT(v.running[1].state == "prefill" && v.running[1].prefill_fraction > 0.41 &&
           v.running[1].prefill_fraction < 0.43);
    EXPECT(v.running[2].state == "waiting" && v.running[2].agent == "junie");
    EXPECT(v.total_tok_s() == 116);
    EXPECT(v.mem.ram_tona == 22e9 && v.recent.size() == 2 && v.recent[1].out_tokens == 1840);
    EXPECT(model_stem(v.model_file) == "Ornith-1.5-35B-Q4_K_M");
}

void test_server_view_states() {
    const ServerView loading =
        parse_status(nlohmann::json::parse(read_text(g_data + "/status-loading.json")), true, "");
    EXPECT(loading.loading() && loading.load_fraction() > 0.79 && loading.load_fraction() < 0.81);
    const ServerView down = parse_status({}, false, "refused");
    EXPECT(!down.up && down.error == "refused" && down.running.empty());
}

void test_old_server_view() {
    // An older server has no engine.active: the engine itself is the one running request
    nlohmann::json old = nlohmann::json::parse(read_text(g_data + "/status-decode.json"));
    old["engine"].erase("active");
    old["engine"]["state"] = "decode";
    EXPECT(parse_status(old, true, "").conversation_count() == 1);
}

void test_start_page_kv_pool_and_parked() {
    nlohmann::json doc = nlohmann::json::parse(read_text(g_data + "/status-decode.json"));
    doc["kv_pool"] = {{"vram_kv_mb", 46.1}, {"gtt_kv_mb", 274.0}, {"headroom_mb", 2560.0}, {"slots_active", 2},
                      {"slots_cold", 2},    {"slots_parked", 1},  {"priority", "work"}};
    doc["vram_reserve"] = nlohmann::json::parse(
        R"({"floor_bytes":2147483648,"observed_other_bytes":2306867200,"effective_reserve_bytes":2684354560,"adaptive":true})");
    doc["engine"]["active"].push_back({{"id", 99},
                                       {"state", "parked"},
                                       {"elapsed", 4.0},
                                       {"prompt", 1000},
                                       {"out_tokens", 20},
                                       {"tok_s", 0.0},
                                       {"origin", {{"agent", "codex"}, {"project", "tona"}, {"role", "subagent"}}}});
    UiState s = state("status-decode.json");
    s.server = parse_status(doc, true, "");
    const KvPoolView& kv = s.server.kv_pool;
    EXPECT(kv.present && kv.slots_active == 2 && kv.slots_cold == 2 && kv.slots_parked == 1 && kv.priority == "work" &&
           kv.reserve_adaptive && kv.effective_reserve_bytes > kv.reserve_floor_bytes);
    const Lines lines = render(s);
    expect_fits(lines, 80, 24);
    const std::string t = plain(lines);
    expect_no_raw_keys(t);
    EXPECT(has(t, "priority work") && has(t, "codex") && has(t, "parked") && has(t, "KV pool") &&
           has(t, "46 MB VRAM · 274 MB RAM") && has(t, "2 cold · 1 parked"));
}

void test_direct_api_and_pi_selector() {
    UiState s = state("status-decode.json");
    s.tab = Tab::Agents;
    s.api_url = "http://127.0.0.1:8662";
    s.api_key = "abcd11112222wxyz";
    s.config.s.api_key = true;
    const std::string masked = plain(render(s));
    EXPECT(has(masked, "( ) Pi") && has(masked, "Direct API") && has(masked, "http://127.0.0.1:8662/v1") &&
           has(masked, "abcd...wxyz  [v] show") && !has(masked, "abcd11112222wxyz"));
    handle_key(s, {KeyCode::Char, 'v'});
    EXPECT(s.show_api_key && has(plain(render(s)), "abcd11112222wxyz  [v] hide"));
    s.agents.field = AgentForm::Agent;
    handle_key(s, {KeyCode::Right, 0});  // Junie
    const std::string junie = plain(render(s));
    EXPECT(!has(junie, "Tools") && !has(junie, "Thinking"));
    handle_key(s, {KeyCode::Right, 0});  // OpenCode
    const std::string opencode = plain(render(s));
    EXPECT(has(opencode, "external skills") && !has(opencode, "Thinking"));
    handle_key(s, {KeyCode::Right, 0});  // Pi
    const std::string pi = plain(render(s));
    EXPECT(agent_name(s.agents.agent) == "pi" && has(agent_command(s), "tona pi") && !has(pi, "Tools") &&
           has(pi, "Thinking"));
    // [v] toggles hide on Settings too, plus off/empty/short key states
    s.tab = Tab::Settings;
    EXPECT(has(plain(render(s)), "abcd11112222wxyz  [v] hide"));
    handle_key(s, {KeyCode::Char, 'v'});
    EXPECT(!s.show_api_key && has(plain(render(s)), "abcd...wxyz  [v] show"));
    s.api_key = "short";
    EXPECT(has(api_key_display(s), "****  [v] show"));
    s.api_key.clear();
    EXPECT(api_key_display(s) == "(not set)");
    s.config.s.api_key = false;
    EXPECT(api_key_display(s) == "off");
}

}  // namespace

int main(int argc, char** argv) {
    return run("client_views", [argc, argv] {
        g_data = argc > 1 ? argv[1] : ".";  // inside run: the copy may throw, and run reports it
        test_coming_task_rows();
        test_server_view();
        test_server_view_states();
        test_old_server_view();
        test_start_page_kv_pool_and_parked();
        test_feed();
        test_start_page();
        test_start_page_memory_without_vram();
        test_start_variants();
        test_models_page();
        test_agents_and_settings_pages();
        test_direct_api_and_pi_selector();
        test_states();
        test_dialogs();
        test_policy_dialog();
        test_download_dialog_shows_the_licence();
        test_download_dialog_without_licence_or_condition();
        test_update_dialog_release_notes();
        test_too_small_and_sizes();
        test_no_color();
    });
}
