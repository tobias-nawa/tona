// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What stays on the screen between keys: a message lives until an action, another page or row, or its time is over;
// the footers list the keys a page offers; the page for a window that is too small names the command that still works
#include "client/tests/client_testkit.h"
#include "client/tests/client_viewkit.h"
#include "client/views/ui.h"
#include "client/views/view.h"

using namespace tona::client;
using namespace tona::test;

namespace {

std::string g_data;  // tests/data/client, the first argument

UiState running() { return test_state("status-decode.json", g_data); }

Key ch(char c) { return {KeyCode::Char, c}; }

std::string footer_of(const UiState& s) {
    const std::string screen = plain(render(s));
    return screen.substr(screen.rfind('\n', screen.size() - 2));
}

void test_message_survives_a_key_that_changes_nothing() {
    UiState s = running();
    s.message = "Saved.";
    handle_key(s, ch('~'));
    EXPECT(s.message == "Saved.");
    handle_key(s, ch('2'));  // another page ends it
    EXPECT(s.message.empty());

    s.message = "Saved.";
    s.tab = Tab::Start;
    EXPECT(handle_key(s, ch('r')).kind == ActionKind::None && s.modal == Modal::Confirm);  // a dialog ends it
    EXPECT(s.message.empty());
}

void test_message_ends_with_its_time() {
    UiState s = running();
    s.now = 1000, s.message = "Saved.";
    age_message(s);
    s.now += kMessageSeconds - 1;
    age_message(s);
    EXPECT(s.message == "Saved.");
    s.now += 1;
    age_message(s);
    EXPECT(s.message.empty());
    s.message = "Another.";  // the time counts from the message that is there now
    s.now += 5;
    age_message(s);
    s.now += kMessageSeconds - 1;
    age_message(s);
    EXPECT(s.message == "Another.");
}

void test_footers_list_what_the_page_offers() {
    UiState s = running();
    s.width = 100, s.height = 30;
    EXPECT(has(footer_of(s), "x stop") && has(footer_of(s), "l log"));
    s.tab = Tab::Settings;
    EXPECT(has(footer_of(s), "r restart") && !has(footer_of(s), "v key"));  // the key shows in the group Access only
    s.settings.group = 2;
    EXPECT(has(footer_of(s), "r restart") && has(footer_of(s), "v key"));
    s.local = false;
    EXPECT(!has(footer_of(s), "r restart") && has(footer_of(s), "v key"));
}

void test_help_and_small_page_match_the_keys() {
    UiState s = running();
    s.width = 100, s.height = 30, s.tab = Tab::Models, s.modal = Modal::Help;
    const std::string help = plain(render(s));
    EXPECT(has(help, "f t m") && has(help, "/ s ") && !has(help, "/ s h"));
    s.modal = Modal::None, s.width = 40, s.height = 10;
    EXPECT(has(plain(render(s)), "tona status"));
}

}  // namespace

int main(int argc, char** argv) {
    g_data = argc > 1 ? argv[1] : ".";
    return run("client_messages", [] {
        test_message_survives_a_key_that_changes_nothing();
        test_message_ends_with_its_time();
        test_footers_list_what_the_page_offers();
        test_help_and_small_page_match_the_keys();
    });
}
