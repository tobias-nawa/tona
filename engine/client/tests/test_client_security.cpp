// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Security regression tests for TUI terminal escape sanitization, poller JSON resilience, and clock_hm bounds.
#include <atomic>
#include <chrono>
#include <climits>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>

#include "base/io/httplib_include.h"
#include "client/agents/agent_launch.h"
#include "client/commands/doctor.h"
#include "client/commands/manage_cmd.h"
#include "client/commands/transcribe_cmd.h"
#include "client/env.h"
#include "client/foreground.h"
#include "client/tests/client_testkit.h"
#include "client/views/format.h"
#include "client/views/server_view.h"
#include "client/views/term.h"
#include "core/catalog.h"
#include "core/policy/use_policy.h"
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
    svr.wait_until_ready();

    Shared sh;
    std::atomic<bool> quit{false}, show_log{false};
    PollerConfig cfg{"http://127.0.0.1:" + std::to_string(port), false, true, &quit, &show_log, {}};
    std::thread poller([&] { poll_status(sh, cfg); });
    for (int i = 0; i < 200 && step.load() < 5; i++) std::this_thread::sleep_for(std::chrono::milliseconds(50));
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

struct StubControl : Control {
    std::string start() override { return ""; }
    std::string stop() override { return ""; }
    std::string restart() override { return ""; }
    std::string download(const std::string&, const std::string&, const LineFn&) override { return ""; }
    std::string remove(const std::string&) override { return ""; }
};

void test_uninstall_rejects_unnormalized_home_symlink_and_root() {
    namespace fs = std::filesystem;
    tona::test::TempDir tmp("sec-uninstall-root");
    const fs::path fake_home = tmp.path() / "home";
    fs::create_directories(fake_home / "versions/0.0.1");
    std::ofstream(fake_home / "keep.txt") << "user data";
    const fs::path home_link = tmp.path() / "home-link";
#ifndef _WIN32
    fs::create_directory_symlink(fake_home, home_link);
#endif

    const char* old_home = std::getenv("HOME");
    const std::string saved_home = old_home ? old_home : "";
    const bool had_home = old_home != nullptr;
    tona::test::set_home(fake_home);

    StubControl ctl;
    std::vector<std::string> bad_roots = {"", "/", "/.", fake_home.string() + "/"};
#ifndef _WIN32
    bad_roots.push_back(home_link.string());
#endif
    for (const std::string& bad : bad_roots) {
        Env env = Env::for_release(bad);
        env.no_systemd = true;
        env.port = 1;
        env.state_dir = (tmp.path() / "state").string();
        env.conf = (tmp.path() / "cfg/tona.conf").string();
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitFailed);
        EXPECT(err.str().contains("not a Tona installation"));
        EXPECT(fs::exists(fake_home / "keep.txt") && fs::exists(fake_home / "versions/0.0.1"));
    }

    if (had_home)
        tona::test::set_env("HOME", saved_home.c_str());
    else
        tona::test::unset_env("HOME");
}

std::string argv_flag_value(const std::vector<std::string>& argv, const std::string& flag) {
    for (size_t i = 0; i + 1 < argv.size(); ++i)
        if (argv[i] == flag) return argv[i + 1];
    return {};
}

bool catalog_has_id(const std::string& path, const std::string& id) {
    const json doc = json::parse(tona::test::read_text(path));
    for (const auto& entry : doc["models"])
        if (entry["id"] == id) return true;
    return false;
}

void test_models_catalog_excludes_unaccepted_and_changed_policy() {
    namespace fs = std::filesystem;
    tona::test::TempDir tmp("sec-catalog-policy");
    Env rel = Env::for_release((tmp.path() / "root").string());
    rel.conf = (tmp.path() / "tona.conf").string();
    rel.state_dir = (tmp.path() / "state").string();

    for (const char* id : {"coder-iq1_m", "ornith-1.5-35b-a3b"}) {
        const tona::install::CatalogEntry* e = tona::install::find_entry(id);
        EXPECT(e != nullptr);
        const fs::path f = tona::install::model_dir(rel.models_dir, *e) / e->files[0].name();
        fs::create_directories(f.parent_path());
        std::ofstream(f) << "x";
    }
    tona::install::Settings s;
    s.model = "coder-iq1_m";
    EXPECT(save_settings(rel, s).empty());

    struct PolicyReset {
        ~PolicyReset() { tona::install::set_policy_source({}); }
    } reset;
    std::string policy_url = "https://example.invalid/policy-v1";
    tona::install::set_policy_source([&](const tona::install::CatalogEntry& e) {
        if (e.id == "ornith-1.5-35b-a3b") return tona::install::UsePolicy{"Test Policy", policy_url, "", ""};
        return tona::install::UsePolicy{};
    });

    // Unaccepted policy-gated model is omitted from models-catalog.json while policy-free active model stays
    const ForegroundPlan p1 = plan_foreground(rel);
    EXPECT(p1.error.empty());
    const std::string cat1 = argv_flag_value(p1.launch.argv, "--models-catalog");
    EXPECT(!cat1.empty() && catalog_has_id(cat1, "coder-iq1_m") && !catalog_has_id(cat1, "ornith-1.5-35b-a3b"));

    // Once accepted, the policy-gated model is included in models-catalog.json
    const tona::install::CatalogEntry* ornith = tona::install::find_entry("ornith-1.5-35b-a3b");
    const tona::install::UsePolicy pol{"Test Policy", policy_url, "", ""};
    const tona::install::PolicyText text{true, "policy text v1", tona::install::policy_hash("policy text v1")};
    EXPECT(tona::install::record_acceptance(*ornith, pol, text, rel.models_dir, "2026-12-13T00:00:00Z").empty());
    const ForegroundPlan p2 = plan_foreground(rel);
    EXPECT(p2.error.empty());
    const std::string cat2 = argv_flag_value(p2.launch.argv, "--models-catalog");
    EXPECT(!cat2.empty() && catalog_has_id(cat2, "coder-iq1_m") && catalog_has_id(cat2, "ornith-1.5-35b-a3b"));

    // Changing the policy URL revokes eligibility until accepted again
    policy_url = "https://example.invalid/policy-v2";
    const ForegroundPlan p3 = plan_foreground(rel);
    EXPECT(p3.error.empty());
    const std::string cat3 = argv_flag_value(p3.launch.argv, "--models-catalog");
    EXPECT(!cat3.empty() && catalog_has_id(cat3, "coder-iq1_m") && !catalog_has_id(cat3, "ornith-1.5-35b-a3b"));
}

void test_npm_cmd_shim_resolution_and_traversal() {
    namespace fs = std::filesystem;
    tona::test::TempDir tmp("sec-npm-shim");
    const fs::path npm_dir = tmp.path() / "npm";
    const fs::path cli_js = (npm_dir / "node_modules" / "@anthropic-ai" / "claude-code" / "cli.js").make_preferred();
    fs::create_directories(cli_js.parent_path());
    std::ofstream(cli_js) << "console.log('ok');\n";
    std::ofstream(npm_dir / "node.exe") << "fake-node";
    const fs::path shim = npm_dir / "claude.cmd";
    std::ofstream(shim)
        << "@ECHO off\r\n\"%dp0%\\node.exe\" \"%dp0%\\node_modules\\@anthropic-ai\\claude-code\\cli.js\" %*\r\n";

    std::string node_out, script_out;
    EXPECT(resolve_npm_cmd_shim(shim.string(), node_out, script_out));
    EXPECT(node_out == (npm_dir / "node.exe").string());
    EXPECT(script_out == cli_js.string());

    // Traversal outside shim directory must be rejected
    const fs::path outside = tmp.path() / "evil.js";
    std::ofstream(outside) << "bad";
    const fs::path bad_shim = npm_dir / "bad.cmd";
    std::ofstream(bad_shim) << "@ECHO off\r\n\"%dp0%\\..\\evil.js\" %*\r\n";
    EXPECT(!resolve_npm_cmd_shim(bad_shim.string(), node_out, script_out));
    EXPECT(!resolve_npm_cmd_shim((npm_dir / "node.exe").string(), node_out, script_out));
}

void test_transcribe_stream_binary_and_bounded() {
    std::string bytes, err;
    std::istringstream empty_in("", std::ios::binary);
    EXPECT(!read_audio_stream(empty_in, 16, bytes, err) && err.contains("empty"));

    const std::string bin = std::string("RIFF\r\n\x1a\x00WAVE", 12);
    std::istringstream ok_in(bin, std::ios::binary);
    EXPECT(read_audio_stream(ok_in, 16, bytes, err) && bytes == bin);

    const std::string huge(128, 'A');
    std::istringstream big_in(huge, std::ios::binary);
    EXPECT(!read_audio_stream(big_in, 32, bytes, err) && bytes.empty() && err.contains("256 MB"));
}

void test_uninstall_yes_never_prompts_for_models() {
    namespace fs = std::filesystem;
    tona::test::TempDir tmp("sec-uninstall-yes-models");
    const fs::path root = tmp.path() / "install";
    fs::create_directories(root / "versions/0.0.1");
    fs::create_directories(root / "models");
    std::ofstream(root / "models/m.gguf") << "model-data";
    Env env = Env::for_release(root.string());
    env.no_systemd = true;
    env.port = 1;
    env.state_dir = (tmp.path() / "state").string();
    env.conf = (tmp.path() / "cfg/tona.conf").string();
    StubControl ctl;
    std::ostringstream out, err;
    int ask_calls = 0;
    Io io{&out, &err, [&](const std::string&) {
              ask_calls++;
              return true;
          }};
    EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
    EXPECT(ask_calls == 0);
    EXPECT(fs::exists(root / "models/m.gguf"));
}

void test_doctor_release_profile_check() {
    namespace fs = std::filesystem;
    tona::test::TempDir tmp("doctor-release-profile");
    const fs::path root = tmp.path() / "install";
    fs::create_directories(root);
    const Env env = Env::for_release(root.string());
    tona::install::Settings s;
    s.model = "coder-iq1_m", s.port = 1;
    EXPECT(tona::install::find_profile(s.model) != nullptr);

    auto find_profile_check = [](const std::vector<Check>& checks) -> const Check* {
        for (const Check& c : checks)
            if (c.name == "profile") return &c;
        return nullptr;
    };

    // Missing profile in a release install must report a profile warning
    const Facts missing = gather_facts(env, s);
    EXPECT(missing.profile_needed && !missing.profile_exists);
    const std::vector<Check> warn_checks = run_checks(missing);
    const Check* warn = find_profile_check(warn_checks);
    EXPECT(warn != nullptr && !warn->ok && warn->fix == "tona setup");

    // Once <root>/profiles/<model>.bin exists, the profile check passes
    fs::create_directories(root / "profiles");
    std::ofstream(root / "profiles" / (s.model + ".bin")) << "IEXP";
    const Facts present = gather_facts(env, s);
    EXPECT(present.profile_needed && present.profile_exists);
    const std::vector<Check> ok_checks = run_checks(present);
    const Check* ok = find_profile_check(ok_checks);
    EXPECT(ok != nullptr && ok->ok && ok->fix.empty());

    // A model without an embedded profile does not require one in release mode
    s.model = "ministral-3-14b";
    EXPECT(tona::install::find_profile(s.model) == nullptr);
    const Facts unprofiled = gather_facts(env, s);
    EXPECT(!unprofiled.profile_needed);
    const std::vector<Check> unprof_checks = run_checks(unprofiled);
    EXPECT(find_profile_check(unprof_checks) == nullptr);

    // Checkout mode still checks toolchain/profiles/<model>.bin for profile_needed
    const fs::path repo = tmp.path() / "repo";
    fs::create_directories(repo / "toolchain/profiles");
    std::ofstream(repo / "toolchain/profiles/coder-iq1_m.bin") << "IEXP";
    s.model = "coder-iq1_m";
    const Facts co = gather_facts(Env::for_checkout(repo.string()), s);
    EXPECT(co.profile_needed && !co.profile_exists);
}

}  // namespace

int main() {
    return tona::test::run("test_client_security", [] {
        test_sanitize_terminal_text();
        test_server_view_sanitizes_and_handles_extreme_time();
        test_clock_hm_extreme_epochs();
        test_poller_handles_non_object_and_malicious_status();
        test_api_key_url_isolation_none_and_doctor();
        test_uninstall_rejects_unnormalized_home_symlink_and_root();
        test_models_catalog_excludes_unaccepted_and_changed_policy();
        test_npm_cmd_shim_resolution_and_traversal();
        test_transcribe_stream_binary_and_bounded();
        test_uninstall_yes_never_prompts_for_models();
        test_doctor_release_profile_check();
    });
}
