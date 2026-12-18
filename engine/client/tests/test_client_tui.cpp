// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Windows console key event translation, remote-URL TUI key/view guards and the key column of the Close dialog.
#include "client/app.h"
#include "client/tests/client_testkit.h"
#include "client/tests/client_viewkit.h"
#include "client/views/screen.h"
#include "client/views/text.h"

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

using namespace tona::client;
using namespace tona::test;

namespace {

std::string g_data;

Key ch(char c) { return {KeyCode::Char, c}; }
Key code(KeyCode c) { return {c, 0}; }

UiState running_state() { return test_state("status-decode.json", g_data); }

void test_win_key_event_translation() {
    uint16_t hi = 0;
    // Key-up, modifier-only, and unknown non-character events never produce bytes
    EXPECT(win_key_event_to_bytes({false, 1, 0x41, 'a', 0}, hi).empty());
    EXPECT(win_key_event_to_bytes({true, 1, 0x10, 0, 0}, hi).empty());  // VK_SHIFT
    EXPECT(win_key_event_to_bytes({true, 1, 0x11, 0, 0}, hi).empty());  // VK_CONTROL
    EXPECT(win_key_event_to_bytes({true, 1, 0x70, 0, 0}, hi).empty());  // VK_F1

    // All navigation and control virtual keys translate cleanly into parse_keys() KeyCodes
    struct VkCase {
        uint16_t vk;
        uint32_t ctrl;
        KeyCode expected;
    };
    const VkCase cases[] = {
        {0x08, 0, KeyCode::Backspace}, {0x09, 0, KeyCode::Tab}, {0x09, 0x0010, KeyCode::BackTab},
        {0x0D, 0, KeyCode::Enter},     {0x1B, 0, KeyCode::Esc}, {0x21, 0, KeyCode::PageUp},
        {0x22, 0, KeyCode::PageDown},  {0x23, 0, KeyCode::End}, {0x24, 0, KeyCode::Home},
        {0x25, 0, KeyCode::Left},      {0x26, 0, KeyCode::Up},  {0x27, 0, KeyCode::Right},
        {0x28, 0, KeyCode::Down},
    };
    for (const VkCase& tc : cases) {
        const std::vector<Key> keys = parse_keys(win_key_event_to_bytes({true, 1, tc.vk, 0, tc.ctrl}, hi));
        EXPECT(keys.size() == 1 && keys[0] == code(tc.expected));
    }

    // Printable ASCII, repeat count (0 -> 1, >1 repeated, >64 clamped), and raw VT passthrough
    EXPECT(win_key_event_to_bytes({true, 0, 0x41, 'a', 0}, hi) == "a");
    EXPECT(win_key_event_to_bytes({true, 3, 0x41, 'x', 0}, hi) == "xxx");
    EXPECT(win_key_event_to_bytes({true, 200, 0x41, 'z', 0}, hi).size() == 64);
    std::string vt = win_key_event_to_bytes({true, 1, 0, 0x1B, 0}, hi);
    vt += win_key_event_to_bytes({true, 1, 0, '[', 0}, hi);
    vt += win_key_event_to_bytes({true, 1, 0, 'A', 0}, hi);
    EXPECT(parse_keys(vt) == std::vector<Key>{code(KeyCode::Up)});

    // UTF-8 encoding for 2-byte BMP, 3-byte BMP, and 4-byte UTF-16 surrogate pair
    EXPECT(win_key_event_to_bytes({true, 1, 0, 0x00E4, 0}, hi) == "\xC3\xA4");
    EXPECT(win_key_event_to_bytes({true, 1, 0, 0x20AC, 0}, hi) == "\xE2\x82\xAC");
    EXPECT(win_key_event_to_bytes({true, 1, 0, 0xDE00, 0}, hi).empty());  // unpaired low surrogate ignored
    EXPECT(win_key_event_to_bytes({true, 1, 0, 0xD83D, 0}, hi).empty() && hi == 0xD83D);
    EXPECT(win_key_event_to_bytes({true, 1, 0, 0xDE00, 0}, hi) == "\xF0\x9F\x98\x80" && hi == 0);
    // A dangling high surrogate is cleared by a subsequent BMP character or VK event
    EXPECT(win_key_event_to_bytes({true, 1, 0, 0xD83D, 0}, hi).empty() && hi == 0xD83D);
    EXPECT(win_key_event_to_bytes({true, 1, 0x26, 0, 0}, hi) == "\x1b[A" && hi == 0);
}

void test_local_start_keys() {
    UiState loc = running_state();
    loc.local = true;
    EXPECT(handle_key(loc, ch('r')).kind == ActionKind::None);
    EXPECT(loc.ask == Ask::Restart);
    loc.modal = Modal::None, loc.ask = Ask::None;
    EXPECT(handle_key(loc, ch('x')).kind == ActionKind::None);
    EXPECT(loc.ask == Ask::StopServer);
    loc.modal = Modal::None, loc.ask = Ask::None;
    EXPECT(handle_key(loc, ch('u')).kind == ActionKind::UpdateKey);
    loc.update.available = true;
    EXPECT(handle_key(loc, ch('u')).kind == ActionKind::None);
    EXPECT(loc.ask == Ask::Update);
    loc.modal = Modal::None, loc.ask = Ask::None;
    EXPECT(handle_key(loc, ch('c')).kind == ActionKind::UpdateKey);
    EXPECT(handle_key(loc, ch('R')).kind == ActionKind::UpdateKey);
    EXPECT(handle_key(loc, ch('l')).kind == ActionKind::ToggleLog);
    EXPECT(handle_key(loc, ch('p')).kind == ActionKind::None);
    EXPECT(loc.project_view == 1);
    EXPECT(handle_key(loc, ch('s')).kind == ActionKind::None);
    EXPECT(handle_key(loc, ch('a')).kind == ActionKind::None);
    EXPECT(loc.tab == Tab::Agents);
}

void test_remote_quit_and_keys() {
    // Remote quit ignores close="ask" and close="stop": never opens Close modal or returns QuitAndStop
    UiState s = running_state();
    s.local = false;
    s.server.up = true;
    s.config.extras["TONA_CLOSE"] = "ask";
    EXPECT(handle_key(s, ch('q')).kind == ActionKind::Quit);
    EXPECT(s.modal == Modal::None);
    s.config.extras["TONA_CLOSE"] = "stop";
    EXPECT(handle_key(s, ch('q')).kind == ActionKind::Quit);
    EXPECT(s.modal == Modal::None);

    // Remote Start page blocks server control and update keys without opening Confirm modals
    for (char k : {'r', 'x', 's', 'u', 'c', 'R'}) {
        s.message.clear();
        const Action a = handle_key(s, ch(k));
        EXPECT(a.kind == ActionKind::None);
        EXPECT(s.modal == Modal::None);
        EXPECT(s.message == tr("msg_remote_readonly"));
    }

    // Remote Start server-down ignores local start/log options
    s.server.up = false;
    EXPECT(handle_key(s, code(KeyCode::Enter)).kind == ActionKind::None);

    // Remote Models Enter, Agents 'w', and Settings 'r' never open local switch/restart confirmations
    s.server.up = true;
    s.tab = Tab::Models;
    s.list.cursor_id = "ornith-1.5-35b-a3b";
    s.message.clear();
    EXPECT(handle_key(s, code(KeyCode::Enter)).kind == ActionKind::None);
    EXPECT(s.modal == Modal::None);
    EXPECT(s.message == tr("msg_remote_readonly"));

    s.tab = Tab::Agents;
    EXPECT(suggest_model(s) != nullptr);
    EXPECT(handle_key(s, ch('w')).kind == ActionKind::None);
    EXPECT(s.modal == Modal::None);
    EXPECT(s.tab == Tab::Models);

    s.tab = Tab::Settings;
    s.message.clear();
    EXPECT(handle_key(s, ch('r')).kind == ActionKind::None);
    EXPECT(s.modal == Modal::None);
    EXPECT(s.message == tr("msg_remote_readonly"));
}

void test_remote_views() {
    UiState s = running_state();
    s.local = false;
    // Running remote Start page hides local restart/switch/update hints
    Lines lines = render(s);
    expect_fits(lines, 80, 24);
    const std::string running_txt = plain(lines);
    EXPECT(!has(running_txt, "restart") && !has(running_txt, "switch model") && !has(running_txt, "update"));
    EXPECT(has(running_txt, "close") && has(running_txt, "help"));

    // Unreachable remote Start page hides local doctor/start-on-free-port options
    s.server = parse_status({}, false, "connection refused");
    for (auto& m : s.catalog) m.present = false;
    s.loaded_id.clear();
    EXPECT(!nothing_installed(s));
    lines = render(s);
    expect_fits(lines, 80, 24);
    const std::string down_txt = plain(lines);
    EXPECT(has(down_txt, "The server at http://127.0.0.1:8662 cannot be reached (connection refused)."));
    EXPECT(has(down_txt, tr("msg_remote_readonly")) && !has(down_txt, "Start on a free port"));

    // Remote Models page does not promise Enter switches the remote model
    s = running_state();
    s.local = false;
    s.tab = Tab::Models;
    s.list.cursor_id = "ornith-1.5-35b-a3b";
    EXPECT(!has(plain(render(s)), "Enter switches to"));

    // Remote API key display does not report local config "off" when watching a remote URL
    s.config.s.api_key = false;
    s.api_key.clear();
    EXPECT(api_key_display(s) == "(not set)");
    s.api_key = "abcd11112222wxyz";
    EXPECT(api_key_display(s) == "abcd...wxyz  [v] show");
}

// Enter runs the highlighted row of the Close dialog: it is printed there and nowhere else, wherever the cursor is
void test_close_dialog_keys() {
    UiState s = running_state();
    s.server.running.clear();  // nobody talks to the server: "Stop the server too" comes first
    s.modal = Modal::Close;
    for (int cursor = 0; cursor < 3; cursor++) {
        s.modal_cursor = cursor;
        int row = 0;
        for (const std::string& line : render(s)) {
            const std::string text = plain(Lines{line});
            if (!has(text, "Stop the server too") && !has(text, "Close the center only") && !has(text, "Cancel "))
                continue;
            EXPECT(has(text, "Enter") == (row == cursor) && has(text, "▸") == (row == cursor));
            row++;
        }
        EXPECT(row == 3);
    }
    s.modal_cursor = 0;  // q closes the center only, whichever row is highlighted
    EXPECT(handle_key(s, ch('q')).kind == ActionKind::Quit && s.modal == Modal::None);
}

#ifndef _WIN32
void test_read_posix_input() {
    int fds[2] = {-1, -1};
    EXPECT(::pipe(fds) == 0);
    bool eof = true;

    // Empty open pipe times out without signaling EOF
    EXPECT(read_posix_input(fds[0], 5, eof).empty() && !eof);

    // Valid bytes are read without setting EOF
    EXPECT(::write(fds[1], "ab", 2) == 2);
    EXPECT(read_posix_input(fds[0], 50, eof) == "ab" && !eof);

    // Buffered byte followed by peer close delivers the byte first, then reports POLLHUP as EOF
    EXPECT(::write(fds[1], "q", 1) == 1);
    EXPECT(::close(fds[1]) == 0);
    EXPECT(read_posix_input(fds[0], 50, eof) == "q" && !eof);
    EXPECT(read_posix_input(fds[0], 50, eof).empty() && eof);

    // Closed fd reports POLLNVAL as EOF
    const int closed_fd = fds[0];
    EXPECT(::close(closed_fd) == 0);
    eof = false;
    EXPECT(read_posix_input(closed_fd, 50, eof).empty() && eof);

    // Regular device at EOF reports POLLIN with read() == 0 as EOF
    const int dev_null = ::open("/dev/null", O_RDONLY);
    EXPECT(dev_null >= 0);
    eof = false;
    EXPECT(read_posix_input(dev_null, 50, eof).empty() && eof);
    EXPECT(::close(dev_null) == 0);
}
#endif

}  // namespace

int main(int argc, char** argv) {
    return run("client_tui", [argc, argv] {
        g_data = argc > 1 ? argv[1] : ".";
        test_win_key_event_translation();
        test_local_start_keys();
        test_remote_quit_and_keys();
        test_remote_views();
        test_close_dialog_keys();
#ifndef _WIN32
        test_read_posix_input();
#endif
    });
}
