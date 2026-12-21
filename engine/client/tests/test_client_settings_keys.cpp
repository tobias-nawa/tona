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
    const std::vector<std::string> groups = setting_groups();
    for (size_t i = 0; i < groups.size(); i++)
        if (groups[i] == "group_access") s.settings.group = i;
    const std::vector<const SettingSpec*> rows = group_rows(s.settings.group);
    for (size_t i = 0; i < rows.size(); i++)
        if (rows[i]->key == "port") s.settings.row = i;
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

void test_group_and_use_help_say_what_they_do() {
    const std::vector<std::string> groups = setting_groups();
    for (const std::string& g : groups) EXPECT(tr(g) != "Start, updates");
    EXPECT(tr("group_start") == "Closing");
    EXPECT(!tr("sethelp_use").contains("does not read"));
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
        test_group_and_use_help_say_what_they_do();
        test_graphics_memory_above_the_card_is_refused();
    });
}
