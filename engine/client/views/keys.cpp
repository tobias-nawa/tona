// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Keys: bytes from the terminal to Key values, and the reducer for the keys that work on every page and in the dialogs.
// The pages' own keys are in keys_pages.cpp.
#include <algorithm>
#include <array>

#include "client/views/keys_internal.h"
#include "client/views/text.h"
#include "client/views/view.h"

namespace tona::client {

namespace {

// ESC [ 1 ~ and 7 ~ Home, 4 ~ and 8 ~ End, 5 ~ and 6 ~ Page Up and Down
int tilde_key(const std::string& bytes, size_t i, Key& out) {
    if (i + 3 >= bytes.size() || bytes[i + 3] != '~') return -1;
    switch (bytes[i + 2]) {
        case '1':
        case '7':
            return (out = {KeyCode::Home, 0}, 3);
        case '4':
        case '8':
            return (out = {KeyCode::End, 0}, 3);
        case '5':
            return (out = {KeyCode::PageUp, 0}, 3);
        case '6':
            return (out = {KeyCode::PageDown, 0}, 3);
        default:
            return -1;
    }
}

// ESC [ A..D arrows, ESC [ Z shift+tab, ESC O A..D the same in application mode; a lone ESC is Esc.
// Returns how many bytes after the ESC belong to the key, or -1 for a sequence we do not know.
int escape_key(const std::string& bytes, size_t i, Key& out) {
    const bool seq = i + 2 < bytes.size() && (bytes[i + 1] == '[' || bytes[i + 1] == 'O');
    if (!seq) return (out = {KeyCode::Esc, 0}, 0);
    switch (bytes[i + 2]) {
        case 'A':
            return (out = {KeyCode::Up, 0}, 2);
        case 'B':
            return (out = {KeyCode::Down, 0}, 2);
        case 'C':
            return (out = {KeyCode::Right, 0}, 2);
        case 'D':
            return (out = {KeyCode::Left, 0}, 2);
        case 'Z':
            return (out = {KeyCode::BackTab, 0}, 2);
        case 'H':
            return (out = {KeyCode::Home, 0}, 2);
        case 'F':
            return (out = {KeyCode::End, 0}, 2);
        default:
            return tilde_key(bytes, i, out);
    }
}

Key plain_key(unsigned char c) {
    if (c == '\r' || c == '\n') return {KeyCode::Enter, 0};
    if (c == 0x7f || c == 0x08) return {KeyCode::Backspace, 0};
    if (c == '\t') return {KeyCode::Tab, 0};
    if (c >= 0x20) return {KeyCode::Char, (char)c};
    return {KeyCode::None, 0};
}

}  // namespace

std::vector<Key> parse_keys(const std::string& bytes) {
    std::vector<Key> keys;
    for (size_t i = 0; i < bytes.size(); i++) {
        Key k{KeyCode::None, 0};
        if ((unsigned char)bytes[i] == 0x1b) {
            const int skip = escape_key(bytes, i, k);
            if (skip < 0) break;  // an escape sequence we do not know: drop the rest of this read
            i += (size_t)skip;
        } else {
            k = plain_key((unsigned char)bytes[i]);
        }
        if (k.code != KeyCode::None) keys.push_back(k);
    }
    return keys;
}

namespace {

// WinUser.h / WinCon.h virtual-key and modifier ABI constants (fixed Windows ABI).
constexpr uint16_t kWinVkBack = 0x08;
constexpr uint16_t kWinVkTab = 0x09;
constexpr uint16_t kWinVkReturn = 0x0D;
constexpr uint16_t kWinVkEscape = 0x1B;
constexpr uint16_t kWinVkPrior = 0x21;
constexpr uint16_t kWinVkNext = 0x22;
constexpr uint16_t kWinVkEnd = 0x23;
constexpr uint16_t kWinVkHome = 0x24;
constexpr uint16_t kWinVkLeft = 0x25;
constexpr uint16_t kWinVkUp = 0x26;
constexpr uint16_t kWinVkRight = 0x27;
constexpr uint16_t kWinVkDown = 0x28;
constexpr uint32_t kWinShiftPressed = 0x0010;
constexpr uint16_t kWinMaxRepeat = 64;

const char* win_vk_sequence(uint16_t vk, uint32_t control_state) {
    if (vk == kWinVkTab) return (control_state & kWinShiftPressed) ? "\x1b[Z" : "\t";
    struct Entry {
        uint16_t vk;
        const char* seq;
    };
    static constexpr std::array<Entry, 11> kMap{{
        {kWinVkBack, "\x7f"},
        {kWinVkReturn, "\r"},
        {kWinVkEscape, "\x1b"},
        {kWinVkPrior, "\x1b[5~"},
        {kWinVkNext, "\x1b[6~"},
        {kWinVkEnd, "\x1b[F"},
        {kWinVkHome, "\x1b[H"},
        {kWinVkLeft, "\x1b[D"},
        {kWinVkUp, "\x1b[A"},
        {kWinVkRight, "\x1b[C"},
        {kWinVkDown, "\x1b[B"},
    }};
    for (const Entry& e : kMap)
        if (e.vk == vk) return e.seq;
    return nullptr;
}

std::string encode_utf8(uint32_t cp) {
    if (cp < 0x80) return std::string(1, static_cast<char>(cp));
    if (cp < 0x800) {
        return {static_cast<char>(0xC0 | (cp >> 6)), static_cast<char>(0x80 | (cp & 0x3F))};
    }
    if (cp < 0x10000) {
        return {static_cast<char>(0xE0 | (cp >> 12)), static_cast<char>(0x80 | ((cp >> 6) & 0x3F)),
                static_cast<char>(0x80 | (cp & 0x3F))};
    }
    return {static_cast<char>(0xF0 | (cp >> 18)), static_cast<char>(0x80 | ((cp >> 12) & 0x3F)),
            static_cast<char>(0x80 | ((cp >> 6) & 0x3F)), static_cast<char>(0x80 | (cp & 0x3F))};
}

std::string repeat_bytes(const std::string& unit, uint16_t repeat_count) {
    const uint16_t count = repeat_count == 0 ? 1 : std::min<uint16_t>(repeat_count, kWinMaxRepeat);
    if (count == 1) return unit;
    std::string out;
    out.reserve(unit.size() * count);
    for (uint16_t i = 0; i < count; ++i) out += unit;
    return out;
}

}  // namespace

std::string win_key_event_to_bytes(const WinKeyEvent& ev, uint16_t& high_surrogate) {
    if (!ev.key_down) return {};
    if (const char* seq = win_vk_sequence(ev.vk, ev.control_state)) {
        high_surrogate = 0;
        return repeat_bytes(seq, ev.repeat_count);
    }
    const uint16_t ch = ev.unicode_char;
    if (ch == 0) return {};
    if (ch >= 0xD800 && ch <= 0xDBFF) {
        high_surrogate = ch;
        return {};
    }
    uint32_t cp = ch;
    if (ch >= 0xDC00 && ch <= 0xDFFF) {
        if (high_surrogate == 0) return {};
        cp = 0x10000u + ((static_cast<uint32_t>(high_surrogate - 0xD800u) << 10) | static_cast<uint32_t>(ch - 0xDC00u));
        high_surrogate = 0;
    } else {
        high_surrogate = 0;
    }
    return repeat_bytes(encode_utf8(cp), ev.repeat_count);
}

namespace {

Action act(ActionKind k, std::string arg = "") { return {k, std::move(arg)}; }

// What Enter does in a Confirm dialog
Action confirmed(UiState& s) {
    const Ask ask = s.ask;
    const std::string arg = s.ask_arg;
    s.modal = Modal::None, s.ask = Ask::None;
    switch (ask) {
        case Ask::SwitchModel:
            return act(ActionKind::SwitchModel, arg);
        case Ask::Restart:
            return act(ActionKind::RestartServer);
        case Ask::Update:
            return act(ActionKind::UpdateKey, "u");
        case Ask::Remove:
            return act(ActionKind::Remove, arg);
        case Ask::StopServer:
            return act(ActionKind::StopServer);
        case Ask::Download: {
            const ModelCard* c = s.offer.find(arg);
            if (c && !c->policy_url.empty() && !c->policy_accepted) {  // the policy is read and accepted first
                s.modal = Modal::Policy, s.ask = Ask::Download, s.ask_arg = arg, s.policy_scroll = 0;
                s.policy = {};
                return act(ActionKind::FetchPolicy, arg);
            }
            return act(ActionKind::Download, arg);
        }
        case Ask::Recommendation:
            return act(ActionKind::ApplyRecommendation, "apply");
        case Ask::LeaveSettings:
            return act(ActionKind::SaveConfig, "leave");
        case Ask::None:
            break;
    }
    return {};
}

// "Leave without saving": the page goes back to what the file holds, then the held key runs
Action discard_and_leave(UiState& s) {
    s.modal = Modal::None, s.ask = Ask::None;
    s.config.s = s.config.base_s, s.config.extras = s.config.base_extras;
    s.settings.dirty = false;
    return handle_key(s, s.pending_key);
}

Action handle_confirm(UiState& s, Key key) {
    if (key.code == KeyCode::Enter) return confirmed(s);
    if (s.ask == Ask::LeaveSettings && key.code == KeyCode::Char && key.ch == 'd') return discard_and_leave(s);
    if (key.code == KeyCode::Esc || key.code == KeyCode::Backspace || (key.code == KeyCode::Char && key.ch == 'n'))
        s.modal = Modal::None, s.ask = Ask::None;
    return {};
}

// The Close dialog: options as close_options() orders them; Space remembers the choice
Action close_choice(UiState& s, int option) {
    s.modal = Modal::None;
    const std::string arg = s.remember_choice ? "remember" : "";
    if (option == 0) return act(ActionKind::Quit, arg);
    if (option == 1) return act(ActionKind::QuitAndStop, arg);
    return {};
}

Action handle_close(UiState& s, Key key) {
    const std::vector<int> options = close_options(s);
    if (key.code == KeyCode::Up) s.modal_cursor = std::max(0, s.modal_cursor - 1);
    if (key.code == KeyCode::Down) s.modal_cursor = std::min((int)options.size() - 1, s.modal_cursor + 1);
    if (key.code == KeyCode::Esc || key.code == KeyCode::Backspace) return close_choice(s, 2);
    if (key.code == KeyCode::Enter) return close_choice(s, options[(size_t)s.modal_cursor]);
    if (key.code == KeyCode::Char && key.ch == 'q') return close_choice(s, 0);
    if (key.code == KeyCode::Char && key.ch == 's') return close_choice(s, 1);
    if (key.code == KeyCode::Char && key.ch == ' ') s.remember_choice = !s.remember_choice;
    return {};
}

// The use-policy dialog: arrows and Space scroll, Enter or a accepts, Esc or n declines (nothing is recorded)
void policy_scroll_key(UiState& s, Key key) {
    const int last = std::max(0, (int)policy_lines(s).size() - kPolicyRows);
    const bool ch = key.code == KeyCode::Char;
    if (key.code == KeyCode::Up || (ch && key.ch == 'k')) s.policy_scroll--;
    if (key.code == KeyCode::Down || (ch && key.ch == 'j')) s.policy_scroll++;
    if (ch && key.ch == ' ') s.policy_scroll += kPolicyRows - 1;
    if (ch && key.ch == 'b') s.policy_scroll -= kPolicyRows - 1;
    if (ch && key.ch == 'g') s.policy_scroll = 0;
    if (ch && key.ch == 'G') s.policy_scroll = last;
    s.policy_scroll = std::clamp(s.policy_scroll, 0, last);
}

Action handle_policy(UiState& s, Key key) {
    policy_scroll_key(s, key);
    const bool ch = key.code == KeyCode::Char;
    const bool ready = s.policy.state == PolicyView::State::Ready;  // nothing to accept before the text is here
    if (ready && (key.code == KeyCode::Enter || (ch && key.ch == 'a'))) {
        const std::string arg = s.ask_arg;
        s.modal = Modal::None, s.ask = Ask::None;
        return act(ActionKind::AcceptPolicy, arg);
    }
    if (key.code == KeyCode::Esc || key.code == KeyCode::Backspace || (ch && key.ch == 'n'))
        s.modal = Modal::None, s.ask = Ask::None;
    return {};
}

Action handle_modal(UiState& s, Key key) {
    switch (s.modal) {
        case Modal::Help:
            if (key.code == KeyCode::Esc || key.code == KeyCode::Backspace ||
                (key.code == KeyCode::Char && key.ch == '?'))
                s.modal = Modal::None;
            return {};
        case Modal::Close:
            return handle_close(s, key);
        case Modal::Confirm:
            return handle_confirm(s, key);
        case Modal::Policy:
            return handle_policy(s, key);
        case Modal::None:
            break;
    }
    return {};
}

void edit_text(std::string& text, Key key) {
    if (key.code == KeyCode::Backspace) {
        // Remove one UTF-8 character: continuation bytes (10xxxxxx) go with their first byte
        while (!text.empty() && ((unsigned char)text.back() & 0xc0) == 0x80) text.pop_back();
        if (!text.empty()) text.pop_back();
    } else if (key.code == KeyCode::Char) {
        text += key.ch;
    }
}

// Leaves the project field; returns whether the folder text may have changed
bool leaves_field(Key key) {
    return key.code == KeyCode::Esc || key.code == KeyCode::Enter || key.code == KeyCode::Tab ||
           key.code == KeyCode::BackTab || key.code == KeyCode::Up || key.code == KeyCode::Down;
}

Action handle_text_field(UiState& s, Key key) {
    if (s.tab == Tab::Models) return handle_models_search(s, key);
    AgentForm& f = s.agents;
    if (!leaves_field(key)) {
        edit_text(f.project, key);
        return {};
    }
    f.field = key.code == KeyCode::Up || key.code == KeyCode::BackTab || key.code == KeyCode::Esc ? AgentForm::Agent
                                                                                                  : AgentForm::Model;
    return {ActionKind::ProjectChanged, ""};
}

void go_tab(UiState& s, Tab tab) { s.tab = tab, s.message.clear(); }

Action ask_confirm(UiState& s, Ask ask, std::string arg) {
    s.modal = Modal::Confirm, s.ask = ask, s.ask_arg = std::move(arg);
    return {};
}

// Close: the saved choice (Settings > Start) decides without asking; a remote server is never ours to stop
Action handle_quit(UiState& s) {
    if (!s.local || !s.server.up) return act(ActionKind::Quit);
    const std::string choice = get_value(s.config, "close");
    if (choice == "keep") return act(ActionKind::Quit);
    if (choice == "stop") return act(ActionKind::QuitAndStop);
    s.modal = Modal::Close, s.modal_cursor = 0, s.remember_choice = false;
    return {};
}

// Keys that leave the Settings page or the centre
bool leaves_settings(Key key) {
    if (key.code == KeyCode::Esc || key.code == KeyCode::Backspace) return true;
    return key.code == KeyCode::Char &&
           (key.ch == 'q' || key.ch == '1' || key.ch == '2' || key.ch == '3' || key.ch == 'w');
}

// Unsaved settings are not dropped by a key that happens to leave: ask first, then play the key again
bool holds_unsaved_settings(const UiState& s, Key key) {
    return s.tab == Tab::Settings && s.settings.dirty && leaves_settings(key);
}

Action handle_global(UiState& s, Key key) {
    if (key.code == KeyCode::Esc || key.code == KeyCode::Backspace) {
        // While a model loads after a switch, Esc on the Models page takes the switch back
        if (s.tab == Tab::Models && !s.switching_from.empty()) return act(ActionKind::SwitchModel, s.switching_from);
        if (s.tab != Tab::Start) go_tab(s, Tab::Start);
        return {};
    }
    if (key.code != KeyCode::Char) return {};
    switch (key.ch) {
        case '1':
            go_tab(s, Tab::Start);
            return {};
        case '2':
            go_tab(s, Tab::Models);
            return {};
        case '3':
            go_tab(s, Tab::Agents);
            return {};
        case '4':
            go_tab(s, Tab::Settings);
            return {};
        case '?':
            s.modal = Modal::Help;
            return {};
        case 'q':
            return handle_quit(s);
        case 'w':
            return switch_key(s);
        default:
            break;
    }
    return {};
}

}  // namespace

namespace {

Action route_key(UiState& s, Key key) {
    if (s.modal != Modal::None) return handle_modal(s, key);
    if (in_text_field(s)) return handle_text_field(s, key);
    Action out;
    if (handle_page(s, key, out)) return out;
    if (holds_unsaved_settings(s, key)) {
        s.pending_key = key;
        return ask_confirm(s, Ask::LeaveSettings, "");
    }
    return handle_global(s, key);
}

}  // namespace

// A message stays through keys that change nothing; an action, another page or dialog, or another row ends it, and the
// key that sets a message of its own replaces it
Action handle_key(UiState& s, Key key) {
    const std::string before = s.message, row = s.list.cursor_id;
    const Tab tab = s.tab;
    const Modal modal = s.modal;
    Action out = route_key(s, key);
    const bool moved = out.kind != ActionKind::None || s.tab != tab || s.modal != modal || s.list.cursor_id != row;
    if (moved && s.message == before) s.message.clear();
    return out;
}

Action ask_for(UiState& s, Ask ask, const std::string& arg) { return ask_confirm(s, ask, arg); }

}  // namespace tona::client
