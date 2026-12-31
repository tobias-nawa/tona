// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The log of the background server: the last error line of a file, the source of the log view on each kind of install,
// the down page after a failed start, and the advice after "Load failed". No terminal, no server.
#include <atomic>
#include <chrono>
#include <fstream>
#include <thread>

#include "client/background.h"
#include "client/commands/doctor.h"
#include "client/commands/service_cmd.h"
#include "client/down_findings.h"
#include "client/server_log.h"
#include "client/tests/client_testkit.h"
#include "client/tests/client_viewkit.h"
#include "client/views/term.h"
#include "core/sys.h"

using namespace tona::client;
using namespace tona::test;
namespace top = tona::top;

namespace {

std::string g_data;

void write_file(const std::filesystem::path& p, const std::string& text) { std::ofstream(p, std::ios::binary) << text; }

void test_last_error_of_file() {
    TempDir dir("server-log");
    const std::string log = (dir.path() / "server.log").string();
    EXPECT(last_error_of_file(log).empty());  // missing file
    write_file(log, "");
    EXPECT(last_error_of_file(log).empty());  // empty file
    write_file(log, "listening on 127.0.0.1:8662\nloading model\nError: DFlash: target_layers entry out of range\n");
    EXPECT(last_error_of_file(log) == "Error: DFlash: target_layers entry out of range");
    write_file(log, "Error: cannot listen on 127.0.0.1:8662\n\n  \n");  // blank lines after it do not hide it
    EXPECT(last_error_of_file(log) == "Error: cannot listen on 127.0.0.1:8662");
    write_file(log, "Error: no model configured\nlistening on 127.0.0.1:8662\n");  // the log went on: no failed start
    EXPECT(last_error_of_file(log).empty());
    write_file(log, "Error while loading: out of memory");  // the agent start prints this form, here without newline
    EXPECT(last_error_of_file(log) == "Error while loading: out of memory");
    write_file(log, "\x1b[31mError: red\x1b[0m\x07\n");  // terminal codes are cleaned
    EXPECT(last_error_of_file(log) == "Error: red");
}

void test_long_log_keeps_the_tail() {
    TempDir dir("server-log-long");
    const std::string log = (dir.path() / "server.log").string();
    std::string text;
    for (int i = 0; i < 30000; i++) text += "request " + std::to_string(i) + " done, 612 tokens\n";
    text += "Error: DFlash: target_layers entry out of range\n";
    EXPECT(text.size() > size_t{655360});
    write_file(log, text);
    EXPECT(last_error_of_file(log) == "Error: DFlash: target_layers entry out of range");
    const std::vector<std::string> lines = read_log_file(log);
    EXPECT(lines.size() == kLogViewLines && lines.back().starts_with("Error: DFlash"));
    EXPECT(lines.front().starts_with("request "));  // never half a line from the cut of the tail
    EXPECT(lines.front().ends_with("done, 612 tokens"));
    write_file(log, std::string(size_t{307200}, 'x') + "\nError: late\n");  // one huge line before the error
    EXPECT(last_error_of_file(log) == "Error: late");
}

void test_memory_errors() {
    EXPECT(is_memory_error("not enough memory for the model"));
    EXPECT(is_memory_error("CUDA cudaMalloc: out of memory"));
    EXPECT(is_memory_error("the VRAM cannot hold the dense weights"));
    EXPECT(!is_memory_error("DFlash: target_layers entry out of range"));
    EXPECT(is_memory_error("Not enough memory for Inkling: it needs 14.0 GB plus 1.0 GB kept free"));
    EXPECT(!is_memory_error("no model file"));
    EXPECT(!is_memory_error(""));
}

Env background_env(const std::string& root) {
    Env env;
    env.release = true, env.no_systemd = true, env.root = root, env.state_dir = root + "/state";
    std::filesystem::create_directories(env.state_dir);
    return env;
}

// macOS and Windows set Env::macos / Env::windows; Env::background() is the one question all three answer, so a Linux
// install without a systemd unit takes the same path as a Mac
void test_log_source_follows_the_unit() {
    TempDir dir("server-log-source");
    Env env = background_env(dir.path().string());
    EXPECT(log_source(env) == tona::install::native_path(env.server_log()));
    Env mac = env;
    mac.no_systemd = false, mac.macos = true;
    EXPECT(log_source(mac) == tona::install::native_path(mac.server_log()));
    Env unit = env;
    unit.no_systemd = false;
    EXPECT(log_source(unit) == "journalctl --user -u tona-server");
}

// The poller of the log view reads the file when it is given one, whatever the platform
void test_poller_reads_the_log_file() {
    TempDir dir("server-log-poller");
    const Env env = background_env(dir.path().string());
    write_file(env.server_log(), "loading model\nError: DFlash: target_layers entry out of range\n");
    top::Shared sh;
    std::atomic<bool> quit{false}, show_log{true};
    top::PollerConfig cfg{"http://127.0.0.1:1", false, true, &quit, &show_log, [] {}};
    cfg.log_file = env.server_log();
    std::thread poller([&] { top::poll_status(sh, cfg); });
    std::vector<std::string> lines;
    for (int i = 0; i < 40 && lines.empty(); i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        std::lock_guard lk(sh.mu);
        lines = sh.log;
    }
    quit = true;
    poller.join();
    EXPECT(lines.size() == 2 && lines[1] == "Error: DFlash: target_layers entry out of range");
}

void test_doctor_names_the_last_start() {
    TempDir dir("server-log-doctor");
    const Env env = background_env(dir.path().string());
    tona::install::Settings s;
    s.model = "coder-iq1_m", s.port = 1;
    auto last_start = [&] {
        for (const Check& c : run_checks(gather_facts(env, s)))
            if (c.name == "last_start") return c;
        return Check{"missing", false, "", ""};
    };
    Check c = last_start();  // no log yet
    EXPECT(c.name == "last_start" && c.ok && c.fix.empty());
    write_file(env.server_log(), "Error: DFlash: target_layers entry out of range\n");
    c = last_start();
    EXPECT(!c.ok && c.detail == "Error: DFlash: target_layers entry out of range" && !c.fix.empty());
    write_file(env.server_log(), "listening on 127.0.0.1:8662\n");
    EXPECT(last_start().ok);
    // A server that answers has started: the old error at the end of a quiet log is not reported
    write_file(env.server_log(), "Error: DFlash: target_layers entry out of range\n");
    tona::install::set_port_probe([](int) { return tona::install::PortState::Ours; });
    EXPECT(last_start().ok);
    tona::install::set_port_probe({});
    EXPECT(!last_start().ok);
}

UiState down_state(const std::string& error_line) {
    UiState s = test_state("status-decode.json", g_data);
    s.server = parse_status({}, false, "connection refused");
    s.checks = {{"binaries", true, "tona-server found", ""},
                {"last_start", error_line.empty(), error_line.empty() ? "no error in the log" : error_line, "x"}};
    s.free_port = 8663;
    return s;
}

// Presses one key (the walk has its own press for byte strings)
Action press(UiState& s, KeyCode code, char ch = 0) { return handle_key(s, Key{code, ch}); }

// The port is held by another program: the "Port" check of `tona doctor` is not ok
UiState busy_state(const std::string& error_line) {
    UiState s = down_state(error_line);
    s.checks.push_back({"port", false, "8662 busy", "another program holds port 8662: tona config set port 8663"});
    return s;
}

void test_down_page_names_the_failure() {
    const std::string why = "Error: DFlash: target_layers entry out of range";
    const std::string failed = plain(render(down_state(why)));
    const size_t title = failed.find("cannot be reached"),
                 cause = failed.find("The last start failed: DFlash: target_layers entry out of range");
    EXPECT(title != std::string::npos && cause != std::string::npos && title < cause);
    EXPECT(cause < failed.find("What Tona found out"));
    EXPECT(has(failed, "Try again") && has(failed, "Read the log"));
    EXPECT(!has(failed, "instead") && !has(failed, "tona.conf"));  // the port is free: no port choice
    const std::string plain_down = plain(render(down_state("")));
    EXPECT(!has(plain_down, "The last start failed") && !has(plain_down, "instead") && !has(plain_down, "tona.conf"));
    EXPECT(has(plain_down, "Start the server on port 8662") && has(plain_down, "Read the log"));
}

// Another program holds the port: the choice of another port is listed, after the start on the configured port, and
// says before Enter what it changes. After a failed start it is there too (the server could not listen).
void test_down_page_offers_another_port_only_when_taken() {
    for (const std::string& error : {std::string(), std::string("Error: cannot listen on 127.0.0.1:8662")}) {
        const std::string t = plain(render(busy_state(error)));
        EXPECT(has(t, "Start on port 8663 instead (changes tona.conf)"));
        EXPECT(has(t, "Port 8662 is taken by another program") &&
               has(t, "Agents and tools on the old port must use 8663"));
        EXPECT(t.find(error.empty() ? "Start the server on port 8662" : "Try again") <
               t.find("Start on port 8663 instead"));
    }
    UiState none = busy_state("");
    none.free_port = 0;  // no free port known: no row that could not start anything
    EXPECT(!has(plain(render(none)), "instead"));
}

// Enter never changes the port unless the cursor was moved to the row of the other port
void test_enter_starts_on_the_configured_port_first() {
    UiState free_port = down_state("");
    EXPECT(press(free_port, KeyCode::Enter).kind == ActionKind::StartServer);
    press(free_port, KeyCode::Down), press(free_port, KeyCode::Down), press(free_port, KeyCode::Down);
    EXPECT(press(free_port, KeyCode::Enter).kind == ActionKind::ToggleLog);  // no row for another port
    for (const std::string& error : {std::string(), std::string("Error: x")}) {
        UiState busy = busy_state(error);
        EXPECT(press(busy, KeyCode::Enter).kind == ActionKind::StartServer);
        press(busy, KeyCode::Down);
        EXPECT(press(busy, KeyCode::Enter).kind == ActionKind::StartOnFreePort);
        press(busy, KeyCode::Down);
        EXPECT(press(busy, KeyCode::Enter).kind == ActionKind::ToggleLog);
    }
}

// The footer lists the keys that work on the down page: s starts, l reads the log when there is one
void test_down_page_footer_lists_start_and_log() {
    UiState s = down_state("");
    std::string t = plain(render(s));
    EXPECT(has(t, "s start") && has(t, "l log") && has(t, "Enter run"));
    EXPECT(press(s, KeyCode::Char, 's').kind == ActionKind::StartServer);
    s.has_log = false;
    t = plain(render(s));
    EXPECT(has(t, "s start") && !has(t, "l log"));
}

// A pid file whose process is gone: ended without a stop; the page says so first
void test_down_page_names_an_end_without_a_stop() {
    UiState s = down_state("");
    EXPECT(!has(plain(render(s)), "ended later without a stop"));
    s.ended_without_stop = true;
    EXPECT(has(plain(render(s)), "The server ended later without a stop"));
}

void test_pid_file_without_process_is_an_end_without_a_stop() {
    TempDir dir("ended-without-stop");
    Env env = background_env(dir.path().string());
    EXPECT(!server_ended_without_stop(env));  // never started, or stopped: no pid file
    write_file(env.server_pid(), "999999999\n");
    EXPECT(server_ended_without_stop(env));
    // An empty pid file is a server between truncate and write while it is young, a server that died there when old
    std::ofstream(env.server_pid()).close();
    EXPECT(!server_ended_without_stop(env));
    std::filesystem::last_write_time(env.server_pid(),
                                     std::filesystem::file_time_type::clock::now() - 2 * kStartWatchWait);
    EXPECT(server_ended_without_stop(env));
    env.no_systemd = false;
    EXPECT(!server_ended_without_stop(env));  // a systemd unit keeps no pid file; its state is the "Service" check
}

// A start that failed after its first seconds leaves the pid file too: the failure line explains it, not "ended
// without a stop"
void test_a_failed_start_is_no_end_without_a_stop() {
    TempDir dir("failed-not-ended");
    const Env env = background_env(dir.path().string());
    tona::install::set_port_probe([](int) { return tona::install::PortState::Free; });
    write_file(env.server_pid(), "999999999\n");
    EXPECT(find_down(env).ended_without_stop);
    EXPECT(crashed_after_start(env));  // the message line when the centre opens and starts the server again
    write_file(env.server_log(), "loading model\nError: tensor blk.0 lies outside the file\n");
    EXPECT(!find_down(env).ended_without_stop);
    EXPECT(!crashed_after_start(env));
    tona::install::set_port_probe({});
}

// The free port is looked for only while another program holds ours; a free configured port offers no other one
void test_find_down_looks_for_a_port_only_when_ours_is_taken() {
    TempDir dir("down-free-port");
    const Env env = background_env(dir.path().string());
    const int ours = env.port;
    tona::install::set_port_probe(
        [ours](int p) { return p == ours ? tona::install::PortState::Busy : tona::install::PortState::Free; });
    EXPECT(find_down(env).free_port == ours + 1);
    tona::install::set_port_probe([](int) { return tona::install::PortState::Free; });
    EXPECT(find_down(env).free_port == 0);
    tona::install::set_port_probe({});
}

void test_shorten_error() {
    EXPECT(shorten_error("Error: DFlash: target_layers entry out of range", 80) ==
           "DFlash: target_layers entry out of range");
    EXPECT(shorten_error("Error while loading: out of memory", 80) == "out of memory");
    EXPECT(shorten_error("no prefix here", 80) == "no prefix here");  // a message without a path stays whole
    // The real case: an absolute path is its file name, the rest of the message stays
    EXPECT(shorten_error("Error: /home/user/.local/share/tona/models/inkling-2-mini-iq3_s/d-q8_0.gguf: file ends in "
                         "the middle of the header",
                         200) == "…/d-q8_0.gguf: file ends in the middle of the header");
    // Spaces in the path: it ends at the colon that the message follows
    EXPECT(shorten_error("Error: /home/my user/My Models/a b.gguf: cannot open", 80) == "…/a b.gguf: cannot open");
    // Windows: drive letter, backslashes, also with forward slashes
    EXPECT(shorten_error("Error: C:\\Users\\Me\\AppData\\models\\m.gguf: file not found", 80) ==
           "…\\m.gguf: file not found");
    EXPECT(shorten_error("Error: D:/models/m.gguf: file not found", 80) == "…/m.gguf: file not found");
    EXPECT(shorten_error("Error: D:\\m.gguf: file not found", 80) ==
           "D:\\m.gguf: file not found");  // no folder to drop
    EXPECT(shorten_error("Error: /m.gguf: file not found", 80) == "/m.gguf: file not found");
    // A path in quotes or brackets, and inside the text
    EXPECT(shorten_error("cannot read '/a/b/c.gguf' now", 80) == "cannot read '…/c.gguf' now");
    EXPECT(shorten_error("cannot read (/a/b/c.gguf) now", 80) == "cannot read (…/c.gguf) now");
    // Things that are no paths: an address, a fraction, a slash alone
    EXPECT(shorten_error("cannot reach http://127.0.0.1:8662/health", 80) ==
           "cannot reach http://127.0.0.1:8662/health");
    EXPECT(shorten_error("needs 3 / 4 of the memory", 80) == "needs 3 / 4 of the memory");
    // A directory with a trailing separator stays whole
    EXPECT(shorten_error("Error: /var/models/: not a file", 80) == "/var/models/: not a file");
    // Very long: cut with an ellipsis at the width, in whole characters
    const std::string cut = shorten_error("Error: " + std::string(300, 'x'), 40);
    EXPECT(top::width(cut) == 40 && cut.ends_with("…"));
    const std::string utf = shorten_error("Error: " + std::string(100, 'a') + "ü" + std::string(100, 'b'), 30);
    EXPECT(top::width(utf) == 30 && utf.ends_with("…") && !has(utf, "\xc3\n"));
    EXPECT(shorten_error("", 40).empty() && shorten_error("Error:", 40).empty());
}

// The Start page after a failed start with the path of a real model file: at 80x24 the two choices are on the screen,
// and the log view shows the newest log lines
void test_failed_start_fits_80x24() {
    const std::string line =
        "Error: /home/user/.local/share/tona/models/inkling-2-mini-iq3_s/dspark-inkling-2-mini-q8_0.gguf: file ends in "
        "the middle of the header";
    UiState s = down_state(line);
    s.width = 80, s.height = 24;
    const Lines page = render(s);
    const std::string text = plain(page);
    EXPECT(page.size() == 24 && has(text, "Try again") && has(text, "Read the log") && has(text, "What you can do"));
    EXPECT(has(text, "The last start failed: …/dspark-inkling-2-mini-q8_0.gguf:") &&
           has(text, "middle of the header"));  // two lines at most
    EXPECT(!has(text, "/home/user/.local/share/tona/models/inkling-2-mini-iq3_s/dspark") || has(text, "Last start"));
    // Short rows with a long address and a long reason: the choices still come first
    s.server = parse_status({}, false, std::string(200, 'z'));
    s.api_url = "http://" + std::string(60, 'h') + ":8662";
    const std::string crowded = plain(render(s));
    EXPECT(has(crowded, "Try again") && has(crowded, "Read the log"));
    s.height = 24, s.width = 80;
    s.show_log = true;
    s.log_source = "/home/user/.local/state/tona/a-long-directory-name/more-directories/and-more/server.log";
    s.log.clear();
    for (int i = 0; i < 40; i++) s.log.push_back("loading step " + std::to_string(i));
    s.log.push_back(line);
    const Lines log_page = render(s);
    const std::string log_text = plain(log_page);
    EXPECT(log_page.size() == 24);
    EXPECT(has(log_text, "file ends in the middle of the header") &&
           has(log_text, "loading step 39"));  // newest at the bottom
    EXPECT(log_text.find("loading step 39") < log_text.find("file ends in the middle of the header"));
    EXPECT(has(log_text, "Log (") && has(log_text, "server.log"));
}

// The rows are the keys: Enter on the first row tries again, on the second reads the log; Esc leaves the log
void test_down_page_keys_after_a_failure() {
    UiState s = down_state("Error: x");
    EXPECT(press(s, KeyCode::Enter).kind == ActionKind::StartServer);
    press(s, KeyCode::Down), press(s, KeyCode::Down), press(s, KeyCode::Down);  // stops at the second row
    EXPECT(press(s, KeyCode::Enter).kind == ActionKind::ToggleLog);
    s.show_log = true;
    EXPECT(press(s, KeyCode::Esc).kind == ActionKind::ToggleLog);
    EXPECT(press(s, KeyCode::Char, 'l').kind == ActionKind::ToggleLog);
    UiState keys = down_state("Error: x");
    EXPECT(press(keys, KeyCode::Char, 's').kind == ActionKind::StartServer);  // same as the "Try again" row
    keys.restarting = true;
    EXPECT(press(keys, KeyCode::Char, 's').kind == ActionKind::None);  // a planned restart takes no key
    keys.restarting = false, keys.local = false;
    EXPECT(press(keys, KeyCode::Char, 's').kind != ActionKind::StartServer);
    UiState plain_down = down_state("");
    EXPECT(press(plain_down, KeyCode::Enter).kind == ActionKind::StartServer);
    plain_down.show_log = true;
    EXPECT(press(plain_down, KeyCode::Esc).kind == ActionKind::ToggleLog);
    UiState running = test_state("status-decode.json", g_data);
    running.show_log = true;
    EXPECT(press(running, KeyCode::Esc).kind == ActionKind::ToggleLog);
}

void test_log_title_names_the_source() {
    UiState s = down_state("");
    s.show_log = true, s.log = {"a line"};
    EXPECT(!has(plain(render(s)), "server.log"));
    s.log_source = "~/.local/state/tona/server.log";
    EXPECT(has(plain(render(s)), "Log (~/.local/state/tona/server.log)"));
}

void test_advice_after_load_failed() {
    auto page = [&](const std::string& error) {
        UiState s = test_state("status-loading.json", g_data);
        nlohmann::json d = nlohmann::json::parse(read_text(g_data + "/status-loading.json"));
        d["error"] = error;
        s.server = parse_status(d, true, "");
        return plain(render(s));
    };
    const std::string memory = page("not enough memory for the model");
    EXPECT(has(memory, "Load failed: not enough memory") && has(memory, "Try a smaller model (key 2)"));
    const std::string other = page("DFlash: target_layers entry out of range");
    EXPECT(has(other, "Load failed: DFlash: target_layers entry out of range"));
    EXPECT(has(other, "Read the log (key l).") && !has(other, "smaller model"));
}

// The memory refusal of the backends reaches the screen whole at 80 and 120 columns: wrapped over lines, its advice
// kept
void test_refusal_wraps_whole() {
    const std::string text =
        "Not enough graphics card memory for Ministral 3: it needs 10.0 GB plus 1.0 GB kept free for other programs, "
        "but "
        "only 8.0 GB are free (4.0 GB are used by other programs). Close programs that use the graphics card, or "
        "choose "
        "a smaller model.";
    for (const int width : {80, 120}) {  // 80 is the smallest screen; below it the client shows its own notice
        UiState s = test_state("status-loading.json", g_data);
        nlohmann::json d = nlohmann::json::parse(read_text(g_data + "/status-loading.json"));
        d["error"] = text;
        s.server = parse_status(d, true, "");
        s.width = width;
        const Lines lines = render(s);
        expect_fits(lines, width, static_cast<int>(lines.size()));
        dump(width == 80 ? "refusal 80" : "refusal 120", lines);
        const std::string screen = plain(lines);
        EXPECT(has(screen, "Close programs that use") && has(screen, "choose") && has(screen, "model."));
        EXPECT(has(screen, "(4.0 GB"));
    }
}

}  // namespace

int main(int argc, char** argv) {
    return run("client_server_log", [argc, argv] {
        g_data = argc > 1 ? argv[1] : ".";
        test_last_error_of_file();
        test_long_log_keeps_the_tail();
        test_memory_errors();
        test_log_source_follows_the_unit();
        test_poller_reads_the_log_file();
        test_doctor_names_the_last_start();
        test_down_page_names_the_failure();
        test_shorten_error();
        test_failed_start_fits_80x24();
        test_down_page_keys_after_a_failure();
        test_down_page_offers_another_port_only_when_taken();
        test_enter_starts_on_the_configured_port_first();
        test_down_page_footer_lists_start_and_log();
        test_down_page_names_an_end_without_a_stop();
        test_pid_file_without_process_is_an_end_without_a_stop();
        test_a_failed_start_is_no_end_without_a_stop();
        test_find_down_looks_for_a_port_only_when_ours_is_taken();
        test_log_title_names_the_source();
        test_advice_after_load_failed();
        test_refusal_wraps_whole();
    });
}
