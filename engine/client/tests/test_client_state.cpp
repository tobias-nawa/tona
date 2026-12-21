// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The state of the centre without a terminal: keys, dialogs, filters, settings table, folder languages, launch history
#include <filesystem>
#include <fstream>

#include "client/commands/doctor.h"
#include "client/history.h"
#include "client/settings.h"
#include "client/tests/client_testkit.h"
#include "client/views/format.h"
#include "client/views/languages.h"
#include "core/hw.h"
#include "offer/offer.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace {

std::string g_data;  // tests/data/client, the first argument

Key ch(char c) { return {KeyCode::Char, c}; }
Key code(KeyCode c) { return {c, 0}; }

UiState running_state() { return test_state("status-decode.json", g_data); }

void test_parse_keys() {
    const std::vector<Key> k = parse_keys("a\x1b[A\x1b[B\x1b[C\x1b[D\x1b[Z\r\x7f\t\x1b");
    EXPECT(k.size() == 10);
    EXPECT(k[0] == ch('a') && k[1] == code(KeyCode::Up) && k[2] == code(KeyCode::Down));
    EXPECT(k[3] == code(KeyCode::Right) && k[4] == code(KeyCode::Left) && k[5] == code(KeyCode::BackTab));
    EXPECT(k[6] == code(KeyCode::Enter) && k[7] == code(KeyCode::Backspace) && k[8] == code(KeyCode::Tab));
    EXPECT(k[9] == code(KeyCode::Esc));
    EXPECT(parse_keys("\x1bOA")[0] == code(KeyCode::Up));  // application mode arrows
}

void test_tabs_and_help() {
    UiState s = running_state();
    handle_key(s, ch('3'));
    EXPECT(s.tab == Tab::Agents);
    handle_key(s, code(KeyCode::Esc));  // Esc on another page goes back to Start
    EXPECT(s.tab == Tab::Start);
    handle_key(s, ch('?'));
    EXPECT(s.modal == Modal::Help);
    handle_key(s, ch('2'));  // nothing but Esc leaves help
    EXPECT(s.modal == Modal::Help && s.tab == Tab::Start);
    handle_key(s, code(KeyCode::Esc));
    EXPECT(s.modal == Modal::None);
    handle_key(s, ch('w'));  // w goes to the model list from every page
    EXPECT(s.tab == Tab::Models);
}

void test_close_dialog() {
    UiState s = running_state();
    EXPECT(handle_key(s, ch('q')).kind == ActionKind::None && s.modal == Modal::Close);
    // Conversations run: "keep the server" first, stopping it is the second entry
    EXPECT(close_options(s) == std::vector<int>({0, 1, 2}));
    EXPECT(handle_key(s, code(KeyCode::Enter)).kind == ActionKind::Quit);
    s.modal = Modal::Close, s.modal_cursor = 0;
    EXPECT(handle_key(s, ch('s')).kind == ActionKind::QuitAndStop);
    s.modal = Modal::Close;
    EXPECT(handle_key(s, code(KeyCode::Esc)).kind == ActionKind::None && s.modal == Modal::None);
    s.modal = Modal::Close, s.modal_cursor = 0;
    handle_key(s, ch(' '));
    EXPECT(s.remember_choice);
    EXPECT(handle_key(s, code(KeyCode::Enter)).arg == "remember");
    // Nobody is talking to the server: stopping it comes first (design: "Läuft kein Gespräch ...")
    s.server.running.clear();
    EXPECT(close_options(s) == std::vector<int>({1, 0, 2}));
    // A remembered choice closes without asking; a server that is down is simply left
    s.config.extras["TONA_CLOSE"] = "stop";
    EXPECT(handle_key(s, ch('q')).kind == ActionKind::QuitAndStop && s.modal == Modal::None);
    s.server.up = false;
    EXPECT(handle_key(s, ch('q')).kind == ActionKind::Quit);
}

// d asks first: the dialog shows the licence, Enter downloads, Esc fetches nothing
void test_download_asks_first(UiState& s) {
    EXPECT(handle_key(s, ch('d')).kind == ActionKind::None && s.modal == Modal::Confirm && s.ask == Ask::Download);
    EXPECT(s.ask_arg == "nemotron-bolt-74b-a9b-24gb");
    EXPECT(handle_key(s, code(KeyCode::Esc)).kind == ActionKind::None && s.modal == Modal::None);
    handle_key(s, ch('d'));
    const Action fetch = handle_key(s, code(KeyCode::Enter));
    EXPECT(fetch.kind == ActionKind::Download && fetch.arg == "nemotron-bolt-74b-a9b-24gb" && s.modal == Modal::None);
}

// First start, nothing installed: the second choice asks before it downloads the recommendation
void test_first_start_download_asks_first() {
    UiState s = running_state();
    s.loaded_id.clear();
    for (auto& m : s.catalog) m.present = false;
    EXPECT(nothing_installed(s));
    s.start_cursor = 0;
    EXPECT(handle_key(s, code(KeyCode::Enter)).kind == ActionKind::RunInstaller);
    s.start_cursor = 1;
    EXPECT(handle_key(s, code(KeyCode::Enter)).kind == ActionKind::None && s.ask == Ask::Download);
    EXPECT(s.ask_arg == s.offer.cards.front().id);
    EXPECT(handle_key(s, code(KeyCode::Enter)).kind == ActionKind::Download);
    s.offer.cards.clear();  // nothing to recommend: the installer is the way
    s.start_cursor = 1;
    EXPECT(handle_key(s, code(KeyCode::Enter)).kind == ActionKind::RunInstaller);
}

// A model with a use policy: the confirmation of the download opens the policy dialog and asks the program for the live
// text; nothing can be accepted before the text is here; Enter then accepts and only then the program records and
// downloads, Esc declines and nothing happens; an accepted policy asks nothing more
static void test_policy_scroll_and_answer(UiState& s);

void test_download_policy_step() {
    UiState s = running_state();
    s.tab = Tab::Models;
    for (ModelCard& c : s.offer.cards)
        if (c.id == "nemotron-bolt-74b-a9b-24gb") {
            c.policy_name = "Model Acceptable Use Policy", c.policy_url = "https://example.org/policy";
            c.policy_read = "2026-11-30";
        }
    s.list.cursor_id = "nemotron-bolt-74b-a9b-24gb";
    EXPECT(handle_key(s, ch('d')).kind == ActionKind::None && s.modal == Modal::Confirm);
    const Action fetch = handle_key(s, code(KeyCode::Enter));
    EXPECT(fetch.kind == ActionKind::FetchPolicy && fetch.arg == "nemotron-bolt-74b-a9b-24gb");
    EXPECT(s.modal == Modal::Policy && s.policy.state == PolicyView::State::Loading && s.policy_scroll == 0);
    EXPECT(handle_key(s, code(KeyCode::Enter)).kind == ActionKind::None && s.modal == Modal::Policy);  // not here yet
    s.policy.state = PolicyView::State::Failed;
    EXPECT(handle_key(s, code(KeyCode::Enter)).kind == ActionKind::None && s.modal == Modal::Policy);  // cannot accept
    test_policy_scroll_and_answer(s);
}

// The text is here: scrolling stops at the ends, Esc declines, Enter accepts, and a recorded acceptance asks no more
void test_policy_scroll_and_answer(UiState& s) {
    s.policy = {PolicyView::State::Ready, std::string(), "", false};
    for (int i = 0; i < 60; i++) s.policy.text += "Rule " + std::to_string(i) + ": do not misuse the model. ";
    EXPECT(handle_key(s, code(KeyCode::Down)).kind == ActionKind::None && s.policy_scroll == 1);
    handle_key(s, ch('G'));
    EXPECT(s.policy_scroll == (int)policy_lines(s).size() - kPolicyRows && s.policy_scroll > 10);
    handle_key(s, code(KeyCode::Down));
    EXPECT(s.policy_scroll == (int)policy_lines(s).size() - kPolicyRows);                          // never past the end
    EXPECT(handle_key(s, code(KeyCode::Esc)).kind == ActionKind::None && s.modal == Modal::None);  // declined
    handle_key(s, ch('d'));
    EXPECT(handle_key(s, code(KeyCode::Enter)).kind == ActionKind::FetchPolicy && s.policy_scroll == 0);
    s.policy = {PolicyView::State::Ready, "Text.", "ab", false};
    const Action accept = handle_key(s, code(KeyCode::Enter));
    EXPECT(accept.kind == ActionKind::AcceptPolicy && accept.arg == "nemotron-bolt-74b-a9b-24gb" &&
           s.modal == Modal::None);
    for (ModelCard& c : s.offer.cards) c.policy_accepted = true;  // recorded: the plain confirmation downloads
    handle_key(s, ch('d'));
    EXPECT(handle_key(s, code(KeyCode::Enter)).kind == ActionKind::Download && s.modal == Modal::None);
}

void test_models_page_keys() {
    UiState s = running_state();
    s.tab = Tab::Models;
    const std::vector<ModelRow> rows = model_rows(s);
    // Installed (loaded first), to download, coming; "fits this PC" hides nothing here (64 GB RAM)
    EXPECT(rows.size() == 4);
    EXPECT(rows[0].card->name == "Coder" && rows[0].loaded && rows[1].card->name == "Ornith");
    EXPECT(rows[2].section == ModelRow::Section::ToDownload && rows[3].section == ModelRow::Section::Coming);
    // The list orders by group and score: Coder, Bolt, Ornith (the alternative), then the coming card
    EXPECT(selected_model(s, rows)->card->name == "Coder");
    handle_key(s, code(KeyCode::Down));
    EXPECT(selected_model(s, rows)->card->name == "Bolt");
    handle_key(s, code(KeyCode::Down));
    const Action asked = handle_key(s, code(KeyCode::Enter));  // Enter on Ornith opens the dialog, nothing happens yet
    EXPECT(asked.kind == ActionKind::None && s.modal == Modal::Confirm && s.ask == Ask::SwitchModel);
    EXPECT(s.ask_arg == "ornith-1.5-35b-a3b");
    const Action go = handle_key(s, code(KeyCode::Enter));
    EXPECT(go.kind == ActionKind::SwitchModel && go.arg == "ornith-1.5-35b-a3b" && s.modal == Modal::None);
    handle_key(s, code(KeyCode::Up));
    test_download_asks_first(s);
    handle_key(s, code(KeyCode::End));
    handle_key(s, code(KeyCode::Enter));  // coming: says so, asks nothing
    EXPECT(s.modal == Modal::None && !s.message.empty());
    s.list.cursor_id = "coder-iq1_m";
    EXPECT(handle_key(s, ch('x')).kind == ActionKind::None && s.modal == Modal::None);  // the loaded model stays
    s.list.cursor_id = "ornith-1.5-35b-a3b";
    handle_key(s, ch('x'));
    EXPECT(s.modal == Modal::Confirm && s.ask == Ask::Remove);
}

// / opens the search: digits, q and ? are text there; Esc clears it, a second Esc leaves the page
void test_models_search() {
    UiState s = running_state();
    s.tab = Tab::Models;
    handle_key(s, ch('/'));
    EXPECT(s.list.typing && in_text_field(s));
    handle_key(s, ch('2')), handle_key(s, ch('q'));
    EXPECT(s.tab == Tab::Models && s.modal == Modal::None && s.list.query == "2q");
    handle_key(s, code(KeyCode::Backspace)), handle_key(s, code(KeyCode::Backspace));
    for (const char c : std::string("orn")) handle_key(s, ch(c));
    handle_key(s, code(KeyCode::Enter));
    EXPECT(!s.list.typing && selected_model(s, model_rows(s))->card->name == "Ornith");
    handle_key(s, code(KeyCode::Esc));  // clears the search, stays on the page
    EXPECT(s.tab == Tab::Models && s.list.query.empty());
    handle_key(s, ch('s'));
    EXPECT(s.list.sort == tona::install::list::Sort::Size);
    handle_key(s, code(KeyCode::Esc));
    EXPECT(s.tab == Tab::Start);
    EXPECT(parse_keys("\x1b[6~\x1b[5~\x1b[H\x1b[F").size() == 4);
    EXPECT(parse_keys("\x1b[6~")[0].code == KeyCode::PageDown && parse_keys("\x1b[F")[0].code == KeyCode::End);
}

void test_models_filters() {
    UiState s = running_state();
    s.tab = Tab::Models;
    handle_key(s, ch('f'));             // task: coding
    EXPECT(model_rows(s).size() == 3);  // Bolt is a knowledge model
    handle_key(s, ch('f'));
    EXPECT(model_rows(s).size() == 1);  // knowledge: Bolt only (the coming card lists coding)
    handle_key(s, ch('f'));
    EXPECT(s.filter.task == 0);
    handle_key(s, ch('t'));  // language: the first of the sorted list, C#
    // The coming row stays: a task without a model is never hidden by the language filter
    EXPECT(model_rows(s).size() == 2 && model_rows(s)[0].card->name == "Coder" && model_rows(s)[1].card->coming);
    s.filter.language = 0;
    s.ram_total_gb = 32;  // Coder (55 GB) and Bolt (41 GB) do not fit this PC: hidden; "m" shows everything again
    EXPECT(model_rows(s).size() == 2 && model_rows(s)[0].card->name == "Ornith");  // and the coming card
    handle_key(s, ch('m'));
    EXPECT(model_rows(s).size() == 4);
}

// A 96 GB Mac (unified memory): the loaded 58 GB Coder fits and is listed under Installed with its Mac speed range.
void test_models_on_a_mac() {
    tona::install::Hardware h;
    h.os = "macos", h.cpu = "Apple M1 Max", h.cpu_vendor = "Apple", h.ram_total = 96LL << 30;
    tona::install::Gpu g;
    g.vendor = "Apple", g.arch = "apple-m1-max", g.vram_total = h.ram_total / 100 * 78;
    h.gpus = {g};
    UiState s = running_state();
    s.tab = Tab::Models;
    s.offer = build_offer(&h);
    s.ram_total_gb = 96.0, s.vram_total_gb = 74.9;
    const std::vector<ModelRow> rows = model_rows(s);
    EXPECT(!rows.empty() && rows[0].card->id == "coder-iq1_m" && rows[0].section == ModelRow::Section::Installed);
    EXPECT(!rows.empty() && rows[0].loaded && rows[0].card->decode_tok_s_hi > rows[0].card->decode_tok_s);
}

void test_agents_page() {
    UiState s = running_state();
    handle_key(s, ch('3'));
    EXPECT(agent_command(s) == "tona claude ~/projects/sensor-daemon");
    handle_key(s, code(KeyCode::Right));
    EXPECT(s.agents.agent == 1 && agent_command(s).starts_with("tona junie"));
    handle_key(s, code(KeyCode::Right));
    EXPECT(s.agents.agent == 2 && agent_command(s).starts_with("tona opencode"));
    handle_key(s, code(KeyCode::Tab));  // Tab moves between the visible fields: now the project text
    EXPECT(s.agents.field == AgentForm::Project && in_text_field(s));
    handle_key(s, ch('q'));  // a text field takes the key: nothing closes, nothing switches
    handle_key(s, ch('2'));
    EXPECT(s.modal == Modal::None && s.tab == Tab::Agents &&
           s.agents.project.ends_with("daemon"
                                      "q2"));
    handle_key(s, code(KeyCode::Backspace));
    handle_key(s, code(KeyCode::Backspace));
    EXPECT(s.agents.project.ends_with("daemon"));
    EXPECT(handle_key(s, code(KeyCode::Enter)).kind == ActionKind::ProjectChanged);  // Enter leaves the field
    EXPECT(!in_text_field(s));
    // OpenCode supports Tools (lean skills) but not Effort: Tab skips Effort and command omits TONA_EFFORT
    s.agents.field = AgentForm::Tools;
    handle_key(s, ch(' '));
    handle_key(s, code(KeyCode::Tab));
    EXPECT(s.agents.field == AgentForm::Agent);
    s.agents.effort = 2;
    EXPECT(agent_command(s) == "TONA_TOOLS=lean tona opencode ~/projects/sensor-daemon");
    // Pi supports Effort (--thinking) but not Tools
    s.agents.agent = 3;
    EXPECT(agent_command(s) == "TONA_EFFORT=high tona pi ~/projects/sensor-daemon");
    // Junie supports neither Tools nor Effort
    s.agents.agent = 1;
    EXPECT(agent_command(s) == "tona junie ~/projects/sensor-daemon");
    // Claude Code supports both Tools and Effort
    s.agents.agent = 0;
    EXPECT(agent_command(s) == "TONA_TOOLS=lean TONA_EFFORT=high tona claude ~/projects/sensor-daemon");
    EXPECT(handle_key(s, code(KeyCode::Enter)).kind == ActionKind::LaunchAgent);
    // default_agent picks the first installed agent alphabetically, falling back to claude (0)
    EXPECT(default_agent([](const std::string& a) { return a == "opencode" || a == "pi"; }) == 2);
    EXPECT(default_agent([](const std::string& a) { return a == "junie" || a == "opencode"; }) == 1);
    EXPECT(default_agent([](const std::string&) { return false; }) == 0);
}

void test_suggestion_never_switches() {
    UiState s = running_state();
    // Rust project, Coder loaded, Ornith installed and strong in Rust: a suggestion
    const ModelCard* c = suggest_model(s);
    EXPECT(c && c->name == "Ornith");
    s.tab = Tab::Agents;
    EXPECT(handle_key(s, ch('w')).kind == ActionKind::None && s.modal == Modal::Confirm);  // w asks, never acts
    s.modal = Modal::None;
    s.languages = {{"Python", 1.0}};  // the loaded model is strong in it: nothing to suggest
    EXPECT(suggest_model(s) == nullptr);
    s.languages = {{"Rust", 1.0}};
    s.catalog[1].present = false;  // Ornith is not installed: nothing to suggest either
    EXPECT(suggest_model(s) == nullptr);
}

void test_settings_page() {
    UiState s = running_state();
    s.config.s.ram_gb = 40;
    handle_key(s, ch('4'));
    EXPECT(setting_groups().size() == 6 && group_rows(0).size() == 4);
    handle_key(s, code(KeyCode::Right));  // first row "use": desktop -> server
    EXPECT(get_value(s.config, "use") == "server" && s.settings.dirty);
    handle_key(s, code(KeyCode::Down));
    handle_key(s, code(KeyCode::Down));
    handle_key(s, code(KeyCode::Right));  // ram_gb + 2
    EXPECT(get_value(s.config, "ram_gb") == "42");
    EXPECT(handle_key(s, ch('s')).kind == ActionKind::SaveConfig);
    handle_key(s, code(KeyCode::Tab));
    EXPECT(s.settings.group == 1 && s.settings.row == 0);
    EXPECT(handle_key(s, ch('r')).kind == ActionKind::None && s.ask == Ask::Restart);
}

void test_settings_table_validates() {
    Config c;
    EXPECT(set_value(c, "port", "8700").empty() && c.s.port == 8700);
    EXPECT(!set_value(c, "port", "80").empty());  // below 1024
    EXPECT(!set_value(c, "port", "abc").empty());
    EXPECT(set_value(c, "priority", "tona").empty() && c.extras["TONA_PRIORITY"] == "tona");
    EXPECT(!set_value(c, "priority", "maybe").empty());  // not one of the choices
    EXPECT(!set_value(c, "model", "x").empty());         // models change with `tona use`
    EXPECT(set_value(c, "oea", "off").empty() && !c.s.oea);
    const SettingSpec& ram = *find_setting("ram_gb");
    EXPECT(step_value(c, ram, 1) == "8" && step_value(c, ram, -1) == "8");  // unset (0) plus a step: the minimum is 8
    c.s.ram_gb = 40;
    EXPECT(step_value(c, ram, 1) == "42" && step_value(c, ram, -1) == "38");
    TempDir dir("client-use-resolve");
    Config live = load_config(Env::for_checkout(dir.path().string()));
    EXPECT(set_value(live, "use", "desktop").empty());
    EXPECT(set_value(live, "use", "server").empty() && live.s.use == "server" && live.s.ram_gb > 0);
}

void write_file(const fs::path& p, size_t bytes) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << std::string(bytes, 'x');
}

void test_language_detection() {
    TempDir dir("client-lang");
    write_file(dir.path() / "src/main.rs", 8100);
    write_file(dir.path() / "src/lib.rs", 100);
    write_file(dir.path() / "run.sh", 1200);
    write_file(dir.path() / "README.md", 5000);             // no source file: ignored
    write_file(dir.path() / "target/debug/big.rs", 50000);  // build output: skipped
    write_file(dir.path() / ".git/hooks/x.py", 50000);      // hidden folder: skipped
    write_file(dir.path() / "node_modules/a/b.js", 50000);
    const std::vector<LanguageShare> l = detect_languages(dir.path().string());
    EXPECT(l.size() == 2 && l[0].language == "Rust" && l[1].language == "Shell/Bash");
    EXPECT(l[0].share > 0.87 && l[0].share < 0.88);
    EXPECT(languages_text(l) == "Rust 87%, Shell/Bash 13%");
    EXPECT(detect_languages((dir.path() / "missing").string()).empty());
    EXPECT(language_of("a.rs") == "Rust" && language_of("Makefile").empty() && language_of("x.CS").empty());
    set_env("HOME", "/home/x");
    EXPECT(expand_home("~/p") == "/home/x/p" && expand_home("/a") == "/a" && expand_home("~u/p") == "~u/p");
}

void test_launch_history() {
    TempDir dir("client-history");
    EXPECT(load_launches(dir.path().string()).empty());  // no file: empty, no error
    for (int i = 0; i < 12; i++)
        EXPECT(record_launch(dir.path().string(), {"claude", "p" + std::to_string(i), "Coder", 100 + i}).empty());
    const std::vector<LaunchEntry> l = load_launches(dir.path().string());
    EXPECT(l.size() == kMaxLaunches && l[0].project == "p11" && l[0].time == 111);  // newest first, capped
    std::ofstream(dir.path() / "launches.json") << "{broken";
    EXPECT(load_launches(dir.path().string()).empty());  // a damaged file is an empty history
    std::ofstream(dir.path() / "launches.json")
        << R"([null,{"agent":null,"project":1,"model":[],"time":"bad"},{"agent":"pi","project":null,"model":42,"time":"x"}])";
    const std::vector<LaunchEntry> typed = load_launches(dir.path().string());
    EXPECT(typed.size() == 1 && typed[0].agent == "pi" && typed[0].project.empty() && typed[0].model.empty() &&
           typed[0].time == 0);
}

}  // namespace

// The offer comes from the shared data: the measured rates, the verdicts per language, "open" where nothing is known
static void test_number_parsing() {
    EXPECT(to_int("8662") == tona::kDefaultPort && to_int("") == 0 && to_int("12x", 7) == 7 && to_int("-3") == -3);
    EXPECT(to_double("14.5") == 14.5 && to_double("abc", 2.5) == 2.5 && to_double("", 1) == 1);
}

static void test_loopback_url() {
    EXPECT(is_loopback_url("http://127.0.0.1:8662"));
    EXPECT(is_loopback_url("http://127.0.0.1"));
    EXPECT(is_loopback_url("https://127.0.0.1:8662/v1"));
    EXPECT(is_loopback_url("http://localhost:8662"));
    EXPECT(is_loopback_url("http://LOCALHOST:8662/health"));
    EXPECT(is_loopback_url("http://[::1]:8662"));
    EXPECT(is_loopback_url("http://[::1]"));
    EXPECT(!is_loopback_url("http://127.0.0.1.evil.com"));
    EXPECT(!is_loopback_url("http://127.0.0.1.evil.com:8662"));
    EXPECT(!is_loopback_url("http://localhost.evil.com:8662"));
    EXPECT(!is_loopback_url("http://evil.com/?x=127.0.0.1"));
    EXPECT(!is_loopback_url("http://127.0.0.1@evil.com:8662"));
    EXPECT(!is_loopback_url("http://evil.com#127.0.0.1"));
    EXPECT(!is_loopback_url("127.0.0.1:8662"));
    EXPECT(!is_loopback_url("http://[::1"));
    EXPECT(!is_loopback_url(""));
}

// every card shows the rate of its own model's card, at the context it names (never another model's)
static void test_card_rates_are_the_models_own(const Offer& o) {
    for (const tona::offer::ModelCard& m : tona::offer::model_cards()) {
        if (!m.listed) continue;  // not in the client's offer
        const ModelCard* c = o.find(m.id);
        const tona::offer::Rate* r = m.rate_at(16384);  // none for a document reader: it has pages per minute
        EXPECT(c && (r ? c->decode_tok_s == r->decode_tps.value_or(0) && c->speed_context == r->context_tokens
                       : !c->decode_tok_s));
    }
}

static void test_offer_languages_and_tasks(const Offer& o);

// A Mac keeps all catalog models visible (so "Too large" models stay discoverable), with Mac estimate ranges.
static void test_offer_on_a_mac() {
    tona::install::Hardware h;
    h.os = "macos", h.cpu = "Apple M1 Max", h.cpu_vendor = "Apple", h.ram_total = 32LL << 30;
    tona::install::Gpu g;
    g.vendor = "Apple", g.arch = "apple-m1-max", g.vram_total = h.ram_total / 100 * 78;
    h.gpus = {g};
    const Offer o = build_offer(&h);
    EXPECT(o.find("coder-iq1_m") && o.find("bienenelfe-1.1-iq2_xs"));
    const ModelCard* ornith = o.find("ornith-1.5-35b-a3b");
    EXPECT(ornith && o.find("nemotron-bolt-74b-a9b-24gb") && o.find("inkling-2-mini-iq3_s"));
    EXPECT(ornith && ornith->decode_tok_s > 0 && ornith->decode_tok_s_hi > ornith->decode_tok_s);
    EXPECT(ornith && ornith->speed_basis == Basis::Provisional && ornith->decode_tok_s_hi < 95.5);
    EXPECT(build_offer(nullptr).cards.size() == o.cards.size());

    // Unmeasured Mac chip clears PC rates to Basis::None rather than leaking RX 9060 XT numbers
    h.cpu = "Apple Unknown", h.gpus[0].arch = "apple-unknown";
    const Offer unk = build_offer(&h);
    const ModelCard* unk_ornith = unk.find("ornith-1.5-35b-a3b");
    EXPECT(unk_ornith && unk_ornith->decode_tok_s == 0 && unk_ornith->speed_basis == Basis::None);

    // Unrecognized Linux or Windows GPU also clears rates to Basis::None instead of leaking RX 9060 XT numbers
    for (const char* os : {"linux", "windows"}) {
        tona::install::Hardware uh;
        uh.os = os, uh.cpu = "Generic x86", uh.ram_total = 32LL << 30;
        tona::install::Gpu ug;
        ug.vendor = "Intel", ug.name = "Arc Unknown", ug.vram_total = 16LL << 30;
        uh.gpus = {ug};
        const Offer uo = build_offer(&uh);
        const ModelCard* uc = uo.find("coder-iq1_m");
        EXPECT(uc && uc->decode_tok_s == 0 && uc->decode_tok_s_hi == 0 && uc->speed_basis == Basis::None);
    }

    // Doctor hardware facts: Apple GPU marks unified memory and records VRAM
    Facts f;
    apply_hw_facts(h, f);
    EXPECT(f.unified_memory && f.vram_total_gb > 20.0);
}

static void test_offer_from_data() {
    const Offer o = build_offer(nullptr);
    const ModelCard* coder = o.find("coder-iq1_m");
    const ModelCard* ornith = o.find("ornith-1.5-35b-a3b");
    EXPECT(coder && ornith && coder->name == "Qwen3.8 Flash Next Coder" && ornith->name == "Ornith 1.5 35B");
    if (!coder || !ornith) return;  // EXPECT records and goes on; the checks below dereference both
    EXPECT(coder->decode_tok_s == 95.1 && coder->speed_context == 16000 && coder->speed_basis == Basis::Measured);
    test_card_rates_are_the_models_own(o);
    EXPECT(o.find("qwen4-35b-a3b") != nullptr);          // Qwen4 35B-A3B is listed in v1.0
    EXPECT(o.find("inkling-2-mini-iq3_s") != nullptr);   // Inkling Mini is listed in v1.0
    EXPECT(o.find("bienenelfe-1.1-iq2_xs") != nullptr);  // Bienenelfe 1.1 is listed in v1.0
    EXPECT(card_strong_in(*coder, "Python") && !card_strong_in(*coder, "Rust"));
    EXPECT(!coder->weak_note.empty() && !coder->open.empty());  // languages without a measurement stay open
    EXPECT(coder->size_gb > 40 && !coder->license.empty());
    EXPECT(basis_word(Basis::Measured) == "measured" && basis_word(Basis::None) == "open");
    test_offer_languages_and_tasks(o);
}

static void test_offer_languages_and_tasks(const Offer& o) {
    EXPECT(build_offer(nullptr).cards.size() == o.cards.size() && !build_offer(nullptr).tasks.empty());
    const tona::offer::ScopedTaskFixture fixture(tona::test::tasks_with_a_coming_one());  // none is coming in the data
    EXPECT(std::ranges::any_of(build_offer(nullptr).tasks,
                               &Task::coming));  // a task without a model is marked, not hidden
}

int main(int argc, char** argv) {
    g_data = argc > 1 ? argv[1] : ".";
    return run("client_state", [] {
        test_parse_keys();
        test_tabs_and_help();
        test_close_dialog();
        test_models_page_keys();
        test_download_policy_step();
        test_models_search();
        test_first_start_download_asks_first();
        test_models_filters();
        test_agents_page();
        test_suggestion_never_switches();
        test_settings_page();
        test_settings_table_validates();
        test_language_detection();
        test_launch_history();
        test_number_parsing();
        test_loopback_url();
        test_offer_from_data();
        test_offer_on_a_mac();
        test_models_on_a_mac();
        test_offer_on_a_mac();
    });
}
