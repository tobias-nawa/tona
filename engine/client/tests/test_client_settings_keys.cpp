// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Settings page keys (#1499): a typed port, the names the page uses, and a graphics memory above the card.
#include "client/env.h"
#include "client/settings.h"
#include "client/tests/client_testkit.h"
#include "client/tests/client_viewkit.h"
#include "client/views/screen.h"
#include "core/room.h"
#include "core/sys.h"

using namespace tona::client;
using namespace tona::test;
namespace in = tona::install;

namespace {

std::string g_data;

UiState settings_state() {
    UiState s = test_state("status-idle.json", g_data);
    s.tab = Tab::Settings;
    s.config.s.port = 8662;
    s.settings.advanced = true;
    const std::vector<SettingsRow> rows = settings_rows(s.settings);
    for (size_t i = 0; i < rows.size(); i++)
        if (rows[i] == SettingsRow::Port) s.settings.row = i;
    return s;
}

void type(UiState& s, const std::string& text) {
    for (const char ch : text) handle_key(s, {KeyCode::Char, ch});
}

// The port is a number the user types: no arrows, digits start the entry, Enter checks and sets it, Esc drops it
void test_port_is_typed() {
    UiState s = settings_state();
    const std::string shown = plain(render(s));
    EXPECT(has(shown, "8662  (type a number)") && !has(shown, "◀ 8662"));
    type(s, "8670");
    EXPECT(s.settings.editing && s.settings.edit == "8670" && has(plain(render(s)), "8670_"));
    handle_key(s, {KeyCode::Enter, 0});
    EXPECT(!s.settings.editing && get_value(s.config, "port") == "8670" && s.settings.dirty);
    type(s, "5");
    handle_key(s, {KeyCode::Esc, 0});  // dropped, and the page is still the Settings page
    EXPECT(!s.settings.editing && get_value(s.config, "port") == "8670" && s.tab == Tab::Settings);
    type(s, "99999");
    handle_key(s, {KeyCode::Enter, 0});
    EXPECT(get_value(s.config, "port") == "8670" && has(s.message, "outside 1024 to 65535"));
    handle_key(s, {KeyCode::Enter, 0});  // Enter alone starts from the value that is there
    EXPECT(s.settings.editing && s.settings.edit == "8670");
}

// The page names the three questions; the Advanced block is closed until it is opened
void test_page_has_three_questions_and_a_closed_advanced_block() {
    UiState s = test_state("status-idle.json", g_data);
    s.tab = Tab::Settings;
    const std::string closed = plain(render(s));
    for (const char* text : {"Room for Tona", "My programs first", "Balanced", "Tona first (a PC just for Tona)",
                             "When you close this window", "Connect other programs", "OpenAI: add /v1",
                             "Only programs with the key", "Advanced"})
        EXPECT(has(closed, text));
    EXPECT(!has(closed, "Memory limit") && !has(closed, "Port"));
    for (const char* gone : {"Parallel agents", "Share experts", "Drafter", "Chat states"}) EXPECT(!has(closed, gone));
    s.config.s.backend = "hip";
    s.height = 50;
    s.settings.row = settings_rows(s.settings, true).size() - 1;  // the Advanced header
    handle_key(s, {KeyCode::Enter, 0});
    const std::string open = plain(render(s));
    for (const char* text : {"Memory limit", "Graphics memory", "Longest chat", "Thinking", "Saved chats", "Port",
                             "Keep the graphics card awake", "z: all back to automatic"})
        EXPECT(has(open, text));
    // Non-HIP backends hide the HIP-only clock-hold row
    s.config.s.backend = "cuda";
    EXPECT(!has(plain(render(s)), "Keep the graphics card awake"));
    EXPECT(settings_rows(s.settings, false).size() + 1 == settings_rows(s.settings, true).size());
    s.config.s.backend = "metal";
    EXPECT(!has(plain(render(s)), "Keep the graphics card awake"));
}

// Room for Tona sets use and priority together; a pair set by hand is shown as the closest answer with a note
void test_room_sets_use_and_priority() {
    UiState s = test_state("status-idle.json", g_data);
    s.tab = Tab::Settings;
    EXPECT(set_value(s.config, "use", "desktop").empty() && set_value(s.config, "priority", "balanced").empty());
    s.settings.row = 2;  // Tona first
    handle_key(s, {KeyCode::Enter, 0});
    EXPECT(get_value(s.config, "use") == "server" && get_value(s.config, "priority") == "tona" && s.settings.dirty);
    EXPECT(room_of(s.config) == Room::Tona);
    s.settings.row = 0;
    handle_key(s, {KeyCode::Char, ' '});
    EXPECT(get_value(s.config, "use") == "desktop" && get_value(s.config, "priority") == "work");
    EXPECT(!has(plain(render(s)), "custom:"));
    EXPECT(set_value(s.config, "use", "server").empty());  // server with priority work: no answer of the page
    EXPECT(room_of(s.config) == Room::Custom && closest_room(s.config) == Room::Work);
    EXPECT(has(plain(render(s)), "custom: use server, priority work"));
    EXPECT(get_value(s.config, "use") == "server");  // not rewritten until the user picks
}

// The limits are automatic when they equal the plan, a number otherwise; Enter goes back to automatic
void test_limits_are_automatic_or_a_number() {
    UiState s = test_state("status-idle.json", g_data);
    s.tab = Tab::Settings, s.settings.advanced = true;
    s.config.planner = [](const in::Settings&, double) { return AutoPlan{46, 14.5, true}; };
    EXPECT(set_value(s.config, "ram_gb", "46").empty() && set_value(s.config, "vram_gb", "14.5").empty());
    const std::string autom = plain(render(s));
    EXPECT(has(autom, "(•) automatic  ( ) ◂ 46 GB ▸") && has(autom, "(all automatic)"));
    const std::vector<SettingsRow> rows = settings_rows(s.settings);
    for (size_t i = 0; i < rows.size(); i++)
        if (rows[i] == SettingsRow::Memory) s.settings.row = i;
    handle_key(s, {KeyCode::Right, 0});
    EXPECT(get_value(s.config, "ram_gb") == "48" && has(plain(render(s)), "( ) automatic  (•) ◂ 48 GB ▸"));
    EXPECT(!has(plain(render(s)), "(all automatic)"));
    handle_key(s, {KeyCode::Enter, 0});
    EXPECT(get_value(s.config, "ram_gb") == "46");
}

// vram_gb above the card is refused by the page and by `tona config set` (the same set_value)
void test_graphics_memory_above_the_card_is_refused() {
    in::set_hardware_probe([](const std::string&) {
        in::Hardware h;
        h.os = "linux", h.ram_total = 64'000'000'000;
        in::Gpu g;
        g.vendor = "AMD", g.arch = "gfx1200", g.vram_total = 17'100'000'000;
        h.gpus.push_back(g);
        return h;
    });
    const Env env = Env::for_checkout("/nonexistent-tona-test");
    Config c;
    c.limit_check = local_limit_check(env);
    EXPECT(set_value(c, "vram_gb", "99").contains("more than the 16 GB"));
    EXPECT(set_value(c, "vram_gb", "16").empty() && get_value(c, "vram_gb") == "16");
    EXPECT(set_value(c, "ram_gb", "200").empty());  // main memory has its own limits
    in::set_hardware_probe({});
}

}  // namespace

int main(int argc, char** argv) {
    return run("client_settings_keys", [argc, argv] {
        g_data = argc > 1 ? argv[1] : ".";
        test_port_is_typed();
        test_page_has_three_questions_and_a_closed_advanced_block();
        test_room_sets_use_and_priority();
        test_limits_are_automatic_or_a_number();
        test_graphics_memory_above_the_card_is_refused();
    });
}
