// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Security regression tests for TUI terminal escape sanitization, poller JSON resilience, and clock_hm bounds.
#include <atomic>
#include <chrono>
#include <climits>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#include "base/io/httplib_include.h"
#include "client/commands/doctor.h"
#include "client/env.h"
#include "client/views/format.h"
#include "client/views/server_view.h"
#include "client/views/term.h"
#include "core/sys.h"
#include "testing/test_support.h"

namespace {

using namespace tona::client;
using namespace tona::top;

void test_sanitize_terminal_text() {
    // OSC 52 clipboard injection (BEL and ST terminated)
    EXPECT(sanitize_terminal_text("ok\x1b]52;c;SGVsbG8=\x07"
                                  "after") == "okafter");
    EXPECT(sanitize_terminal_text("ok\x1b]52;c;SGVsbG8=\x1b\\"
                                  "after") == "okafter");
    // CSI SGR, screen clear, and cursor move sequences
    EXPECT(sanitize_terminal_text("\x1b[31mred\x1b[0m\x1b[2Jclean") == "redclean");
    // DCS sequence
    EXPECT(sanitize_terminal_text("a\x1bP1$r0m\x1b\\b") == "ab");
    // C0 controls and DEL
    EXPECT(sanitize_terminal_text(std::string("hi\0\x07\x08\r\n\x1f\x7f"
                                              "there",
                                              14)) == "hithere");
    // Raw 8-bit C1 CSI/OSC and UTF-8 encoded C1 (C2 80..C2 9F)
    EXPECT(sanitize_terminal_text("x\x9b"
                                  "31my\x9d"
                                  "52;c;foo\x9c"
                                  "z") == "xyz");
    EXPECT(sanitize_terminal_text("x\xc2\x9b"
                                  "31my\xc2\x9d"
                                  "52;c;foo\xc2\x9c"
                                  "z") == "xyz");
    // Valid printable UTF-8 text is preserved untouched
    EXPECT(sanitize_terminal_text("M\xc3\xbcnchen \xe2\x80\x93 \xe2\x80\xa6") ==
           "M\xc3\xbcnchen \xe2\x80\x93 \xe2\x80\xa6");
}

void test_server_view_sanitizes_and_handles_extreme_time() {
    const json status = {
        {"ready", true},
        {"error",
         "\x1b]52;c;ZGF0YQ==\x07"
         "boom"},
        {"config", {{"model", "coder\x1b[2J.gguf"}, {"drafter", "mtp\x07"}}},
        {"engine",
         {{"active",
           {{{"state", "decode"},
             {"origin", {{"agent", "\x1b[31mclaude"}, {"project", "proj\x1b]0;title\x07"}, {"role", "main\r\n"}}},
             {"tok_s", 50.0}}}}}},
        {"recent", {{{"time", 1e20}, {"agent", "a\x1b[1m"}, {"project", "p\x1b]52;c;x\x07"}, {"out", 10}}}},
    };
    const ServerView v = parse_status(status, true, "\x1b[31merr");
    EXPECT(v.error == "boom");
    EXPECT(v.model_file == "coder.gguf");
    EXPECT(v.drafter == "mtp");
    EXPECT(v.running.size() == 1);
    EXPECT(v.running[0].agent == "claude" && v.running[0].project == "proj" && v.running[0].role == "main");
    EXPECT(v.recent.size() == 1 && v.recent[0].agent == "a" && v.recent[0].project == "p");
    EXPECT(clock_hm(v.recent[0].time) == "--:--");
}

void test_clock_hm_extreme_epochs() {
    EXPECT(clock_hm(0).size() == 5);
    EXPECT(clock_hm(-1) == "--:--");
    EXPECT(clock_hm(LLONG_MIN) == "--:--");
    EXPECT(clock_hm(LLONG_MAX) == "--:--");
    EXPECT(clock_hm(1000000000000000000LL) == "--:--");
    EXPECT(age(1e20).ends_with(" h"));
    EXPECT(age(-5.0) == "0 s");
}

void test_poller_handles_non_object_and_malicious_status() {
    std::atomic<int> step{0};
    httplib::Server svr;
    svr.Get("/status", [&](const httplib::Request&, httplib::Response& res) {
        const int s = step.fetch_add(1);
        if (s == 0)
            res.set_content("[]", "application/json");
        else if (s == 1)
            res.set_content("null", "application/json");
        else if (s == 2)
            res.set_content(R"({"engine": 123, "recent": [{"project": "x"}]})", "application/json");
        else if (s == 3)
            res.set_content(std::string(500, '[') + std::string(500, ']'), "application/json");
        else
            res.set_content(
                R"({"engine":{"active":[{"id":1,"state":"decode","out_tokens":5,"origin":{"project":"ok\u001b]52;c;abc\u0007"}}]}})",
                "application/json");
    });
    const int port = svr.bind_to_any_port("127.0.0.1");
    EXPECT(port > 0);
    std::thread http([&] { svr.listen_after_bind(); });

    Shared sh;
    std::atomic<bool> quit{false}, show_log{false};
    PollerConfig cfg{"http://127.0.0.1:" + std::to_string(port), false, true, &quit, &show_log, {}};
    std::thread poller([&] { poll_status(sh, cfg); });
    for (int i = 0; i < 60 && step.load() < 5; i++) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    quit = true;
    poller.join();
    svr.stop();
    http.join();

    std::lock_guard lk(sh.mu);
    EXPECT(step.load() >= 5);
    bool found_clean = false;
    for (const std::string& p : sh.projects) {
        EXPECT(!p.contains('\x1b') && !p.contains('\x07'));
        if (p == "ok") found_clean = true;
    }
    EXPECT(found_clean);
}

void test_api_key_url_isolation_none_and_doctor() {
    namespace fs = std::filesystem;
    tona::test::TempDir tmp("sec-apikey");
    const fs::path home = tmp.path() / "home";
    const fs::path cfg_dir = tona::test::config_dir_of(home);
    fs::create_directories(cfg_dir);
    fs::create_directories(tmp.path() / "work");
    std::ofstream(cfg_dir / "api-key") << "local-secret\n";
    const fs::path custom_key = tmp.path() / "custom.key";
    std::ofstream(custom_key) << "custom-secret\r\n";
    const fs::path remote_key = tmp.path() / "remote.key";
    std::ofstream(remote_key) << "remote-secret\n";

    const char* old_home = std::getenv("HOME");
    const std::string saved_home = old_home ? old_home : "";
    const bool had_home = old_home != nullptr;
#ifdef _WIN32
    const char* old_local = std::getenv("LOCALAPPDATA");
    const std::string saved_local = old_local ? old_local : "";
    const bool had_local = old_local != nullptr;
#endif
    tona::test::set_home(home);
    tona::test::unset_env("TONA_API_KEY_FILE");

    Env env = Env::for_checkout(tmp.path().string());
    env.port = 1;

    // Loopback URLs get the local key; remote URLs never receive the local key without explicit env override
    EXPECT(load_api_key_for_url(env, "http://127.0.0.1:8662") == "local-secret");
    EXPECT(load_api_key_for_url(env, "http://localhost:8662") == "local-secret");
    EXPECT(load_api_key_for_url(env, "https://remote.example").empty());
    EXPECT(load_api_key_for_url(env, "http://192.168.1.50:8662").empty());
    EXPECT(load_api_key_for_url(env, "http://127.0.0.1.evil.com:8662").empty());

    // TONA_API_KEY_FILE=none never reads ./none from CWD
    const fs::path prev_cwd = fs::current_path();
    std::ofstream(tmp.path() / "none") << "cwd-trap-secret\n";
    fs::current_path(tmp.path());
    tona::test::set_env("TONA_API_KEY_FILE", "none");
    EXPECT(resolve_local_api_key_file(env).empty());
    EXPECT(load_local_api_key(env).empty());
    EXPECT(load_api_key_for_url(env, "http://127.0.0.1:8662").empty());
    EXPECT(load_api_key_for_url(env, "https://remote.example").empty());
    const Facts none_facts = gather_facts(env, load_settings(env));
    EXPECT(!none_facts.key_needed && none_facts.key_path.empty());
    fs::current_path(prev_cwd);
    tona::test::unset_env("TONA_API_KEY_FILE");

    // Explicit env TONA_API_KEY_FILE overrides TONA_API_KEY_FILE=none in tona.conf and attaches to remote URLs
    std::ofstream(env.conf) << "TONA_API_KEY_FILE=none\n";
    EXPECT(resolve_local_api_key_file(env).empty());
    tona::test::set_env("TONA_API_KEY_FILE", remote_key.string().c_str());
    EXPECT(load_local_api_key(env) == "remote-secret");
    EXPECT(load_api_key_for_url(env, "https://remote.example") == "remote-secret");
    EXPECT(load_api_key_for_url(env, "http://192.168.1.50:8662") == "remote-secret");
    tona::test::unset_env("TONA_API_KEY_FILE");

    // tona doctor honors custom TONA_API_KEY_FILE from tona.conf
    std::ofstream(env.conf) << "TONA_API_KEY_FILE=" << custom_key.string() << "\n";
    const Facts custom_facts = gather_facts(env, load_settings(env));
    EXPECT(custom_facts.key_needed && custom_facts.key_exists &&
           custom_facts.key_path == tona::install::native_path(custom_key.string()));

    if (had_home)
        tona::test::set_env("HOME", saved_home.c_str());
    else
        tona::test::unset_env("HOME");
#ifdef _WIN32
    if (had_local)
        tona::test::set_env("LOCALAPPDATA", saved_local.c_str());
    else
        tona::test::unset_env("LOCALAPPDATA");
#endif
}

}  // namespace

int main() {
    return tona::test::run("test_client_security", [] {
        test_sanitize_terminal_text();
        test_server_view_sanitizes_and_handles_extreme_time();
        test_clock_hm_extreme_epochs();
        test_poller_handles_non_object_and_malicious_status();
        test_api_key_url_isolation_none_and_doctor();
    });
}
