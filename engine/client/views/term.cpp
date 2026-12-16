// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Formatting, ANSI drawing and terminal handling of tona.
#include "client/views/term.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <format>

#ifdef _WIN32
#include "core/sys.h"
#endif
#include "update/updater.h"

namespace tona::top {

double jnum(const json& j, const char* key, double fallback) {
    if (!j.is_object()) return fallback;
    const auto it = j.find(key);
    return it != j.end() && it->is_number() ? it->get<double>() : fallback;
}

std::string jstr(const json& j, const char* key, const std::string& fallback) {
    if (!j.is_object()) return fallback;
    const auto it = j.find(key);
    return it != j.end() && it->is_string() ? it->get<std::string>() : fallback;
}

std::string paint(const char* color, const std::string& text) { return color + text + kReset; }

namespace {

bool is_st_introducer(uint8_t b) { return b == 0x9D || b == 0x90 || b == 0x98 || b == 0x9E || b == 0x9F; }

bool is_esc_st_introducer(uint8_t b) { return b == ']' || b == 'P' || b == 'X' || b == '^' || b == '_'; }

size_t skip_csi(std::string_view s, size_t i) {
    while (i < s.size()) {
        const auto b = static_cast<uint8_t>(s[i]);
        if (b >= 0x30 && b <= 0x3F) {
            i++;
            continue;
        }
        break;
    }
    while (i < s.size()) {
        const auto b = static_cast<uint8_t>(s[i]);
        if (b >= 0x20 && b <= 0x2F) {
            i++;
            continue;
        }
        break;
    }
    if (i < s.size()) {
        const auto b = static_cast<uint8_t>(s[i]);
        if (b >= 0x40 && b <= 0x7E) i++;
    }
    return i;
}

size_t skip_st_string(std::string_view s, size_t i) {
    while (i < s.size()) {
        const auto b = static_cast<uint8_t>(s[i]);
        if (b == 0x07 || b == 0x9C) return i + 1;
        if (b == 0x1B && i + 1 < s.size() && s[i + 1] == '\\') return i + 2;
        if (b == 0xC2 && i + 1 < s.size() && static_cast<uint8_t>(s[i + 1]) == 0x9C) return i + 2;
        i++;
    }
    return s.size();
}

size_t skip_esc(std::string_view s, size_t i) {
    if (i + 1 >= s.size()) return s.size();
    const auto next = static_cast<uint8_t>(s[i + 1]);
    if (next == '[') return skip_csi(s, i + 2);
    if (is_esc_st_introducer(next)) return skip_st_string(s, i + 2);
    size_t j = i + 1;
    while (j < s.size() && static_cast<uint8_t>(s[j]) >= 0x20 && static_cast<uint8_t>(s[j]) <= 0x2F) j++;
    if (j < s.size() && static_cast<uint8_t>(s[j]) >= 0x30 && static_cast<uint8_t>(s[j]) <= 0x7E) j++;
    return j;
}

bool is_utf8_cont(uint8_t b) { return (b & 0xC0) == 0x80; }

bool valid_utf8_3(uint8_t b0, uint8_t b1, uint8_t b2) {
    if (!is_utf8_cont(b2)) return false;
    if (b0 == 0xE0) return b1 >= 0xA0 && b1 <= 0xBF;
    if (b0 == 0xED) return b1 >= 0x80 && b1 <= 0x9F;
    return is_utf8_cont(b1);
}

bool valid_utf8_4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
    if (!is_utf8_cont(b2) || !is_utf8_cont(b3)) return false;
    if (b0 == 0xF0) return b1 >= 0x90 && b1 <= 0xBF;
    if (b0 == 0xF4) return b1 >= 0x80 && b1 <= 0x8F;
    return is_utf8_cont(b1);
}

size_t utf8_seq_len(std::string_view s, size_t i) {
    const auto b0 = static_cast<uint8_t>(s[i]);
    if (b0 >= 0xC2 && b0 <= 0xDF && i + 1 < s.size()) return is_utf8_cont(static_cast<uint8_t>(s[i + 1])) ? 2 : 0;
    if (b0 >= 0xE0 && b0 <= 0xEF && i + 2 < s.size())
        return valid_utf8_3(b0, static_cast<uint8_t>(s[i + 1]), static_cast<uint8_t>(s[i + 2])) ? 3 : 0;
    if (b0 >= 0xF0 && b0 <= 0xF4 && i + 3 < s.size())
        return valid_utf8_4(b0, static_cast<uint8_t>(s[i + 1]), static_cast<uint8_t>(s[i + 2]),
                            static_cast<uint8_t>(s[i + 3]))
                   ? 4
                   : 0;
    return 0;
}

size_t skip_c1(std::string_view s, uint8_t code, size_t after) {
    if (code == 0x9B) return skip_csi(s, after);
    if (is_st_introducer(code)) return skip_st_string(s, after);
    return after;
}

// Index of the final byte of the escape sequence that starts at s[i]
size_t escape_end(const std::string& s, size_t i) {
    while (i < s.size() && (s[i] < '@' || s[i] > '~' || s[i] == '[')) i++;
    return i;
}

bool starts_character(char c) { return ((unsigned char)c & 0xc0) != 0x80; }

}  // namespace

std::string sanitize_terminal_text(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        const auto b = static_cast<uint8_t>(text[i]);
        if (b == 0x1B) {
            i = skip_esc(text, i);
            continue;
        }
        if (b < 0x20 || b == 0x7F) {
            i++;
            continue;
        }
        if (b < 0x80) {
            out += static_cast<char>(b);
            i++;
            continue;
        }
        if (b == 0xC2 && i + 1 < text.size()) {
            const auto b1 = static_cast<uint8_t>(text[i + 1]);
            if (b1 >= 0x80 && b1 <= 0x9F) {
                i = skip_c1(text, b1, i + 2);
                continue;
            }
        }
        if (const size_t len = utf8_seq_len(text, i); len > 0) {
            out.append(text.data() + i, len);
            i += len;
            continue;
        }
        i = (b <= 0x9F) ? skip_c1(text, b, i + 1) : (i + 1);
    }
    return out;
}

std::string sanitize_terminal_lines(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        const size_t end = nl == std::string_view::npos ? text.size() : nl;
        out += sanitize_terminal_text(text.substr(pos, end - pos));
        if (nl == std::string_view::npos) break;
        out += '\n';
        pos = nl + 1;
    }
    return out;
}

int width(const std::string& s) {
    int w = 0;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\x1b') {
            i = escape_end(s, i);
            continue;
        }
        if (starts_character(s[i])) w++;
    }
    return w;
}

std::string fit(const std::string& s, int w) {
    std::string o;
    int n = 0;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\x1b') {
            const size_t begin = i;
            i = escape_end(s, i);
            o.append(s, begin, i - begin + 1);
            continue;
        }
        if (starts_character(s[i])) {
            if (n == w) break;
            n++;
        }
        o += s[i];
    }
    return o + kReset + std::string(std::max(0, w - n), ' ');
}

std::string right(const std::string& s, int w) { return std::string(std::max(0, w - width(s)), ' ') + s; }

std::string repeat(const char* glyph, int n) {
    std::string o;
    for (int i = 0; i < n; i++) o += glyph;
    return o;
}

namespace {

#ifdef _WIN32
DWORD saved_in_mode = 0;
DWORD saved_out_mode = 0;
bool saved_in_ok = false;
bool saved_out_ok = false;
bool terminal_raw = false;

void write_terminal(const char* s) {
    DWORD written = 0;
    WriteFile(GetStdHandle(STD_OUTPUT_HANDLE), s, static_cast<DWORD>(std::strlen(s)), &written, nullptr);
}
#else
termios saved_termios;
bool terminal_raw = false;

void write_terminal(const char* s) { (void)!write(STDOUT_FILENO, s, std::strlen(s)); }
#endif

void on_signal(int sig) {
    term_restore();
    signal(sig, SIG_DFL);
    raise(sig);
}

}  // namespace

void term_restore() {
    if (!terminal_raw) return;
    terminal_raw = false;
#ifdef _WIN32
    if (saved_in_ok) SetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), saved_in_mode);
    if (saved_out_ok) SetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), saved_out_mode);
#else
    tcsetattr(STDIN_FILENO, TCSANOW, &saved_termios);
#endif
    write_terminal("\x1b[0m\x1b[?25h\x1b[?1049l");
}

void term_setup() {
#ifdef _WIN32
    HANDLE hin = GetStdHandle(STD_INPUT_HANDLE), hout = GetStdHandle(STD_OUTPUT_HANDLE);
    saved_in_ok = GetConsoleMode(hin, &saved_in_mode) != 0;
    saved_out_ok = GetConsoleMode(hout, &saved_out_mode) != 0;
    if (saved_in_ok) {
        // Clear line/echo, mouse/window events, and VT input so ReadConsoleInputW gets structured KEY_EVENTs without
        // waking on mouse or resize noise. Keep ENABLE_PROCESSED_INPUT so Ctrl+C still raises SIGINT.
        const DWORD in_mode = saved_in_mode & ~(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT | ENABLE_MOUSE_INPUT |
                                                ENABLE_WINDOW_INPUT | ENABLE_VIRTUAL_TERMINAL_INPUT);
        SetConsoleMode(hin, in_mode);
    }
    if (saved_out_ok) SetConsoleMode(hout, saved_out_mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    terminal_raw = true;
    std::atexit(term_restore);
    for (int s : {SIGINT, SIGTERM}) signal(s, on_signal);
#else
    tcgetattr(STDIN_FILENO, &saved_termios);
    termios t = saved_termios;
    t.c_lflag &= ~(ICANON | ECHO);
    t.c_cc[VMIN] = 0, t.c_cc[VTIME] = 0;
    tcsetattr(STDIN_FILENO, TCSANOW, &t);
    terminal_raw = true;
    std::atexit(term_restore);
    for (int s : {SIGINT, SIGTERM, SIGHUP, SIGQUIT}) signal(s, on_signal);
#endif
    write_terminal("\x1b[?1049h\x1b[?25l");
}

std::string run(const std::string& cmd, std::string* all) {
#ifdef _WIN32
    std::string out = tona::install::run(cmd).out;
#else
    std::string out;
    int fds[2];
    if (pipe(fds) == 0) {
        const pid_t pid = fork();
        if (pid == 0) {
            // child: stdin from /dev/null, stdout and stderr into the pipe
            const int null_fd = open("/dev/null", O_RDONLY);
            if (null_fd >= 0) dup2(null_fd, STDIN_FILENO);  // without /dev/null the child keeps our stdin
            dup2(fds[1], STDOUT_FILENO);
            dup2(fds[1], STDERR_FILENO);
            close(fds[0]);
            close(fds[1]);
            execl("/bin/sh", "sh", "-c", cmd.c_str(), static_cast<char*>(nullptr));
            _exit(127);
        }
        close(fds[1]);
        char b[512];
        for (ssize_t n; (n = read(fds[0], b, sizeof b)) > 0;) out.append(b, (size_t)n);
        close(fds[0]);
        if (pid > 0) waitpid(pid, nullptr, 0);
    }
#endif
    if (all) *all = out;
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    const size_t nl = out.rfind('\n');
    return nl == std::string::npos ? out : out.substr(nl + 1);
}

int Shared::project(const std::string& name) {
    const std::string clean = sanitize_terminal_text(name);
    const std::string n = clean.empty() ? "–" : clean;
    for (size_t i = 0; i < projects.size(); i++)
        if (projects[i] == n) return (int)i;
    projects.push_back(n);
    return (int)projects.size() - 1;
}

namespace {

constexpr auto kConfirmWindow = std::chrono::seconds(5);

// First press arms, the same key again within the window confirms
bool confirmed(char key, KeyConfirm& c) {
    const auto now = std::chrono::steady_clock::now();
    if (c.key == key && now - c.at < kConfirmWindow) {
        c.key = 0;
        return true;
    }
    c = {key, now};
    return false;
}

}  // namespace

std::string update_key(tona::update::Updater* updater, char key, KeyConfirm& confirm) {
    if (!updater || !updater->view().enabled) return "Updates: this is a source checkout, use git pull and just build";
    const tona::update::UpdateView v = updater->view();
    if (key == 'c') {
        if (!confirmed(key, confirm))
            return v.checks_on
                       ? "Press c again to turn update checks off"
                       : "Press c again to turn update checks on (contacts GitHub, nothing else leaves this machine)";
        updater->set_checks(!v.checks_on);
    } else if (key == 'r') {
        if (!confirmed(key, confirm)) return "Press r again to go back to the previous version (restarts the server)";
        updater->roll_back();
    } else if (v.available) {
        updater->install();
    } else {
        return v.checks_on ? "No update known; checks run at start and once a day" : "Update checks are off, press c";
    }
    return "";
}

}  // namespace tona::top
