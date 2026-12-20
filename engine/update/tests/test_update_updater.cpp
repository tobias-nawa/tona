// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The updater as tona drives it: checks only when switched on, once per start, in the background, install and
// switch, failures reported without touching the installed version.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "testing/test_support.h"
#include "update/activate.h"
#include "update/config.h"
#include "update/state.h"
#include "update/tests/update_testkit.h"
#include "update/tests/update_teststatus.h"
#include "update/updater.h"

using namespace tona::test;
namespace fs = std::filesystem;
namespace {

struct Rig {
    TempDir dir;
    TestServer server;
    FakeStatus status;
    up::UpdateEnv env;
    std::atomic<int> restarts{0};

    explicit Rig(const std::string& name) : dir(name), env(make_env(server, dir.path())) {}

    up::SwitchConfig switch_config() {
        up::SwitchConfig sw;
        sw.status_url = status.url();
        sw.poll_ms = 20;
        sw.ready_seconds = 3;
        sw.idle_seconds = 3;
        sw.restart = [this](std::string&) {
            restarts++;
            return true;
        };
        return sw;
    }
    std::unique_ptr<up::Updater> make(bool release = true) {
        return std::make_unique<up::Updater>(env, switch_config(), release);
    }
};

template <class Pred>
bool wait_until(Pred done, int seconds = 10) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (!done()) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
}

bool idle(const up::Updater& u) { return u.view().phase == up::UpdateView::Phase::Idle; }

void test_checks_are_off_by_default() {
    Rig rig("updater-off");
    rig.server.serve_latest(make_release("0.3.0", 3));
    auto u = rig.make();
    EXPECT(!u->view().checks_on);
    u->tick();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT(rig.server.hits("/releases/latest/download/manifest.json") == 0);
    EXPECT(rig.server.hits("/releases/latest/download/manifest.json.minisig") == 0);
    u->install();  // nothing known, nothing happens
    EXPECT(idle(*u) && !u->view().available);
}

void test_not_a_release_installation() {
    Rig rig("updater-source");
    rig.server.serve_latest(make_release("0.3.0", 3));
    auto u = rig.make(false);
    u->set_checks(true);
    u->tick();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT(!u->view().enabled);
    EXPECT(rig.server.hits("/releases/latest/download/manifest.json") == 0);
}

// "latest" names no release while only release candidates exist: for an installed candidate the 404 is no failure,
// for a stable install it is
void test_no_stable_release_yet() {
    const auto check = [](const std::string& installed) {
        Rig rig("updater-no-stable-" + installed);
        auto u = rig.make();
        u->set_checks(true);  // creates the private install root
        std::filesystem::create_directories(rig.env.layout.root / "versions" / installed);
        std::filesystem::create_directory_symlink("versions/" + installed, rig.env.layout.current());
        u->tick();
        EXPECT(wait_until([&] { return rig.server.hits("/releases/latest/download/manifest.json.minisig") > 0; }));
        EXPECT(wait_until([&] { return idle(*u) && u->view().message != "Update checks are on"; }));
        return u->view();
    };
    const up::UpdateView candidate = check("1.0.0-rc.4");
    EXPECT(!candidate.failed && !candidate.available && candidate.message == "No stable release yet");
    const up::UpdateView stable = check("1.0.0");
    // #1498: the screen reads plainly, the address stays in the detail
    EXPECT(stable.failed && stable.message == "No update information found." &&
           stable.detail.contains("signature download failed") && stable.detail.contains("manifest.json.minisig"));
}

void test_enable_check_install() {
    Rig rig("updater-flow");
    FakeRelease r = make_release("0.3.0", 3);
    r.manifest["severity"] = "security";
    r.sign(main_key());
    rig.server.serve_latest(r);
    {
        auto u = rig.make();
        u->set_checks(true);
        EXPECT(u->view().checks_on);
    }
    auto u = rig.make();  // a new start reads the persisted choice
    EXPECT(u->view().checks_on);
    u->tick();
    EXPECT(wait_until([&] { return u->view().available; }));
    const up::UpdateView v = u->view();
    EXPECT(v.version == "0.3.0" && v.security && v.changelog == "Test release 0.3.0");
    EXPECT(v.download_bytes == make_release("0.3.0", 3).manifest["files"][0]["size"].get<uint64_t>() * 3 ||
           v.download_bytes > 0);
    // Once per start: more ticks do not fetch again
    const int hits = rig.server.hits("/releases/latest/download/manifest.json");
    for (int i = 0; i < 5; i++) u->tick();
    EXPECT(rig.server.hits("/releases/latest/download/manifest.json") == hits);

    u->install();
    EXPECT(wait_until([&] { return idle(*u) && !u->view().available && rig.restarts > 0; }));
    EXPECT(!u->view().failed);
    EXPECT(up::linked_version(rig.env.layout, "current") == "0.3.0");
    EXPECT(up::load_state(rig.env.layout).state.checks_enabled);  // the install kept the setting
    EXPECT(up::load_state(rig.env.layout).state.seq == 3);
}

void test_failures_are_reported() {
    Rig rig("updater-fail");
    FakeRelease r = make_release("0.3.0", 3);
    r.signature = other_key().sign_file(r.manifest_text, comment_for(3, "0.3.0"));
    rig.server.serve_latest(r);
    auto u = rig.make();
    u->set_checks(true);
    u->tick();
    EXPECT(wait_until([&] { return u->view().failed; }));
    EXPECT(u->view().message.contains("signature"));
    EXPECT(!u->view().available);
    EXPECT(!fs::exists(rig.env.layout.versions() / "0.3.0"));
    // Unreachable server: the same, without a crash
    TempDir dir2("updater-down");
    up::UpdateEnv env2 = rig.env;
    env2.base = up::parse_base("http://127.0.0.1:1/releases").value_or(up::UpdateBase{});
    env2.layout.root = dir2.path() / "tona";
    up::Updater u2(env2, rig.switch_config(), true);
    u2.set_checks(true);
    u2.tick();
    EXPECT(wait_until([&] { return u2.view().failed; }));
}

void test_install_failure_leaves_current() {
    Rig rig("updater-install-fail");
    const FakeRelease first = make_release("0.3.0", 3);
    rig.server.serve_latest(first);
    auto u = rig.make();
    u->set_checks(true);
    u->tick();
    EXPECT(wait_until([&] { return u->view().available; }));
    rig.server.set("/releases/download/v0.3.0/tona-server", Route(std::string("not what the manifest says")));
    u->install();
    EXPECT(wait_until([&] { return u->view().failed; }));
    EXPECT(u->view().message.contains("nothing changed"));
    EXPECT(up::linked_version(rig.env.layout, "current").empty());
    EXPECT(rig.restarts == 0);
}

void test_roll_back_key() {
    Rig rig("updater-rollback");
    for (const char* v : {"0.3.0", "0.4.0"}) {
        fs::create_directories(rig.env.layout.version(v));
        up::activate_version(rig.env.layout, v);
    }
#ifndef _WIN32
    ::chmod(rig.env.layout.root.c_str(), 0700);
#endif
    auto u = rig.make();
    u->roll_back();
    EXPECT(wait_until([&] { return rig.restarts == 1 && idle(*u); }));
    EXPECT(up::linked_version(rig.env.layout, "current") == "0.3.0");
    EXPECT(!u->view().failed);
}

// #1504: after a rollback `previous` is the newer release; a second roll back must not go forward again
void test_second_roll_back_says_nothing_to_roll_back_to() {
    Rig rig("updater-rollback-twice");
    for (const char* v : {"0.3.0", "0.4.0"}) {
        fs::create_directories(rig.env.layout.version(v));
        up::activate_version(rig.env.layout, v);
    }
#ifndef _WIN32
    ::chmod(rig.env.layout.root.c_str(), 0700);
#endif
    auto u = rig.make();
    u->roll_back();
    EXPECT(wait_until([&] { return rig.restarts == 1 && idle(*u); }));
    u->roll_back();
    EXPECT(wait_until([&] { return idle(*u) && u->view().failed; }));
    EXPECT(u->view().message.contains("nothing to roll back to") && u->view().message.contains("0.4.0"));
    EXPECT(up::linked_version(rig.env.layout, "current") == "0.3.0" && rig.restarts == 1);
}

void test_runs_from_release() {
    up::Layout l;
#if defined(_WIN32)
    l.root = "C:/tona-nonexistent-root";
    EXPECT(up::Updater::runs_from_release(l, "C:/tona-nonexistent-root/versions/0.3.0/bin/tona.exe"));
    EXPECT(up::Updater::runs_from_release(l, "C:\\tona-nonexistent-root\\versions\\0.3.0\\bin\\tona.exe"));
    EXPECT(!up::Updater::runs_from_release(l, "C:/tona-nonexistent-root/versions"));
    EXPECT(!up::Updater::runs_from_release(l, "C:/tona-nonexistent-root/current/bin/tona.exe"));
    EXPECT(!up::Updater::runs_from_release(l, "C:/tona-nonexistent-root/versions-evil/bin/tona.exe"));
#elif defined(__APPLE__)
    l.root = "/tmp/tona-nonexistent-root";
    // /tmp is a symlink to /private/tmp on macOS, and the root is compared canonically
    EXPECT(up::Updater::runs_from_release(l, "/private/tmp/tona-nonexistent-root/versions/0.3.0/bin/tona"));
    EXPECT(!up::Updater::runs_from_release(l, "/tmp/tona-nonexistent-root/versions"));
    EXPECT(!up::Updater::runs_from_release(l, "/tmp/tona-nonexistent-root/current/bin/tona"));
    EXPECT(!up::Updater::runs_from_release(l, "/tmp/tona-nonexistent-root/versions-evil/bin/tona"));
#else
    l.root = "/tmp/tona-nonexistent-root";
    EXPECT(up::Updater::runs_from_release(l, "/tmp/tona-nonexistent-root/versions/0.3.0/bin/tona"));
    EXPECT(!up::Updater::runs_from_release(l, "/tmp/tona-nonexistent-root/versions"));
    EXPECT(!up::Updater::runs_from_release(l, "/tmp/tona-nonexistent-root/current/bin/tona"));
    EXPECT(!up::Updater::runs_from_release(l, "/tmp/tona-nonexistent-root/versions-evil/bin/tona"));
#endif
    EXPECT(!up::Updater::runs_from_release(l, "/home/user/inference-engine/work/build/tona"));
    EXPECT(!up::Updater::runs_from_release(l, ""));
}

void test_base_url_rules() {
    const auto remote = up::parse_base("https://github.com/o/r/releases");
    EXPECT(remote.has_value());
    EXPECT(!remote.value_or(up::UpdateBase{}).allow_http_loopback);
    const auto parsed = up::parse_base("http://127.0.0.1:8123/releases");
    EXPECT(parsed.has_value());
    const up::UpdateBase local = parsed.value_or(up::UpdateBase{});
    EXPECT(local.allow_http_loopback);
    EXPECT(local.manifest_url() == "http://127.0.0.1:8123/releases/latest/download/manifest.json");
    EXPECT(local.asset_url("0.3.0", "tona-server") == "http://127.0.0.1:8123/releases/download/v0.3.0/tona-server");
    for (const char* bad :
         {"http://example.com/r", "http://127.0.0.1.evil.example/r", "http://127.0.0.1/r", "http://localhost:80/r",
          "https://github.com/o/r/", "https://github.com/o?x=1", "https://user@github.com/o", "https://github.com",
          "https://github.com/o r", "HTTPS://github.com/o", "ftp://github.com/o", "", "https://github.com/o#frag",
          "http://127.0.0.1:99999/r"})
        EXPECT(!up::parse_base(bad).has_value());
}

void test_environment() {
    std::string why;
    unset_env("TONA_UPDATE_BASE");
    const auto def = up::resolve_base(why);
    EXPECT(def.has_value() && def->url == "https://github.com/tobias-nawa/tona/releases");
    set_env("TONA_UPDATE_BASE", "http://evil.example/r");
    EXPECT(!up::resolve_base(why).has_value() && !why.empty());  // never a silent fallback
    set_env("TONA_UPDATE_BASE", "http://127.0.0.1:9/r");
    EXPECT(up::resolve_base(why).has_value());
    unset_env("TONA_UPDATE_BASE");
    set_env("TONA_INSTALL_DIR", "/some/where");
    EXPECT(up::install_root() == "/some/where");
    unset_env("TONA_INSTALL_DIR");
#ifdef _WIN32
    const char* app = std::getenv("LOCALAPPDATA");  // a Windows user has it; the Unix rules below need it away
    const std::string saved_app = app ? app : "";
    unset_env("LOCALAPPDATA");
#endif
    set_env("XDG_DATA_HOME", "/data");
    EXPECT(up::install_root() == "/data/tona");
    unset_env("XDG_DATA_HOME");
    set_env("HOME", "/home/x");
    EXPECT(up::install_root() == "/home/x/.local/share/tona");
#ifdef _WIN32
    set_env("LOCALAPPDATA", "C:/AppData/Local");  // wins over HOME of a Unix shell
    EXPECT(up::install_root() == "C:/AppData/Local/tona");
    EXPECT(up::state_dir() == "C:/AppData/Local/tona/state");
    if (!saved_app.empty()) set_env("LOCALAPPDATA", saved_app.c_str());
#endif
}

void test_default_updater_from_environment() {
    TempDir dir("updater-default");
    set_env("TONA_INSTALL_DIR", (dir.path() / "tona").string().c_str());
    set_env("TONA_UPDATE_BASE", "http://evil.example/r");
    std::string note;
    EXPECT(up::make_default_updater("http://127.0.0.1:1", note) == nullptr);
    EXPECT(!note.empty());
    set_env("TONA_UPDATE_BASE", "http://127.0.0.1:9/r");
    note.clear();
    const auto u = up::make_default_updater("http://127.0.0.1:1", note);
    EXPECT(u != nullptr && note.empty());
    EXPECT(u && !u->view().enabled);  // this test binary does not run from <root>/versions
    unset_env("TONA_UPDATE_BASE");
    unset_env("TONA_INSTALL_DIR");
}

void test_unreadable_state_blocks_switching_on() {
    Rig rig("updater-badstate");
    fs::create_directories(rig.env.layout.root);
#ifndef _WIN32
    ::chmod(rig.env.layout.root.c_str(), 0700);
#endif
    std::ofstream(rig.env.layout.state()) << "not json";
    auto u = rig.make();
    u->set_checks(true);
    EXPECT(u->view().failed && !u->view().checks_on);
    EXPECT(u->view().message.contains("state.json"));
}

void test_install_failure_message() {
    const up::InstallOutcome reverted{.ok = false, .error = "cannot write (activation rolled back)"};
    const std::string m_rev = up::install_failure_message(reverted);
    EXPECT(m_rev.contains("nothing changed") && m_rev.contains("activation rolled back"));

    const up::InstallOutcome stuck{
        .ok = false, .error = "disk full (rollback failed; current remains on 0.4.0)", .activation_changed = true};
    const std::string m_stuck = up::install_failure_message(stuck);
    EXPECT(!m_stuck.contains("nothing changed") && m_stuck.contains("current remains on 0.4.0"));
}

void test_default_switch_config_no_systemd() {
    TempDir dir("updater-switch-cfg");
    const up::Layout layout{dir.path() / "root"};
    const up::SwitchConfig systemd_sw = up::default_switch_config(layout, "http://127.0.0.1:8662", true);
    EXPECT(!systemd_sw.restart && static_cast<bool>(systemd_sw.alive));
    const up::SwitchConfig bg_sw = up::default_switch_config(layout, "http://127.0.0.1:8662", false);
    EXPECT(static_cast<bool>(bg_sw.restart) && static_cast<bool>(bg_sw.alive));
}

void test_platform_switch_replaces_same_version() {
    TempDir dir("updater-platform-switch");
    TestServer server;
    const std::string plat_a = "linux-x86_64-hip";
    const std::string plat_b = "linux-x86_64-cuda";
    const std::string srv_a = "hip-server-binary-v1";
    const std::string srv_b = "cuda-server-binary-v1";
    auto sha_hex = [](const std::string& body) {
        up::Sha256 h;
        h.update(body.data(), body.size());
        const auto d = h.finish();
        return up::to_hex(d.data(), d.size());
    };

    FakeRelease rel;
    rel.version = "0.5.0";
    rel.seq = 5;
    rel.manifest = {{"schema", 1},
                    {"product", "tona"},
                    {"version", rel.version},
                    {"seq", rel.seq},
                    {"released", "2026-11-05T12:00:00Z"},
                    {"expires", "2027-05-05T12:00:00Z"},
                    {"commit", std::string(40, 'c')},
                    {"severity", "normal"},
                    {"changelog", "Multi-platform test"},
                    {"files", json::array({{{"path", "bin/tona-server"},
                                            {"asset", "hip-tona-server"},
                                            {"platform", plat_a},
                                            {"size", srv_a.size()},
                                            {"sha256", sha_hex(srv_a)},
                                            {"mode", "0755"}},
                                           {{"path", "bin/tona-server"},
                                            {"asset", "cuda-tona-server"},
                                            {"platform", plat_b},
                                            {"size", srv_b.size()},
                                            {"sha256", sha_hex(srv_b)},
                                            {"mode", "0755"}}})}};
    rel.assets = {{"hip-tona-server", srv_a}, {"cuda-tona-server", srv_b}};
    rel.sign(main_key());
    server.serve_latest(rel);

    up::UpdateEnv env = make_env(server, dir.path());
    env.platform = plat_a;
    auto chk = up::check_for_update(env);
    EXPECT(chk.kind == up::CheckOutcome::Kind::Available);
    auto r1 = up::install_release(env, chk.release, {});
    EXPECT(r1.ok && !r1.already_installed);
    EXPECT(read_file((env.layout.current() / "bin/tona-server").string()) == srv_a);

    // Same version, different platform: must stage and replace versions/0.5.0 instead of skipping staging.
    env.platform = plat_b;
    auto chk2 = up::check_for_update(env);
    EXPECT(chk2.kind != up::CheckOutcome::Kind::Failed);
    auto r2 = up::install_release(env, chk2.release, {});
    EXPECT(r2.ok && !r2.already_installed);
    EXPECT(read_file((env.layout.current() / "bin/tona-server").string()) == srv_b);
    const up::StateResult st = up::load_state(env.layout);
    EXPECT(st.ok && st.state.platform == plat_b);
}

void test_install_root_from_exe_and_precedence() {
    EXPECT(!up::self_exe().empty());

    // Standard release layouts: <root>/versions/<v>/bin/<exe> and <root>/current/bin/<exe>
    EXPECT(up::install_root_from_exe("/opt/tona/versions/1.0.0/bin/tona") == fs::path("/opt/tona"));
    EXPECT(up::install_root_from_exe("/opt/tona/versions/v1.0.0/bin/tona.exe") == fs::path("/opt/tona"));
    EXPECT(up::install_root_from_exe("/opt/tona/current/bin/tona") == fs::path("/opt/tona"));
    EXPECT(up::install_root_from_exe("/opt/tona/current/bin/tona.exe") == fs::path("/opt/tona"));
    EXPECT(up::install_root_from_exe("/opt/tona/Versions/1.0.0/BIN/tona.exe") == fs::path("/opt/tona"));
    EXPECT(up::install_root_from_exe("/opt/tona/CURRENT/Bin/tona.exe") == fs::path("/opt/tona"));
    EXPECT(up::install_root_from_exe("/opt/tona/versions/1.0.0/bin/./tona") == fs::path("/opt/tona"));
    EXPECT(up::install_root_from_exe("C:/custom/tona/versions/v1.0.0/bin/tona.exe") == fs::path("C:/custom/tona"));
#ifdef _WIN32
    EXPECT(up::install_root_from_exe("C:\\custom\\tona\\versions\\v1.0.0\\bin\\tona.exe") ==
           fs::path("C:\\custom\\tona"));
    EXPECT(up::install_root_from_exe("C:\\custom\\tona\\current\\bin\\tona.exe") == fs::path("C:\\custom\\tona"));
    EXPECT(!up::install_root_from_exe("C:\\versions\\1.0.0\\bin\\tona.exe").has_value());
    EXPECT(!up::install_root_from_exe("C:\\current\\bin\\tona.exe").has_value());
#endif

    // Non-matching dev, system, shallow, or malformed paths return nullopt
    for (const char* non_release :
         {"", "tona", "/tona", "/bin/tona", "/usr/local/bin/tona", "/home/u/repo/work/build/engine/tona",
          "/current/bin/tona", "/versions/1.0.0/bin/tona", "versions/1.0.0/bin/tona", "current/bin/tona",
          "../versions/1.0.0/bin/tona", "/opt/tona/versions/1.0.0/bin/", "/opt/tona/versions/bin/tona",
          "/opt/tona/versions/1.0.0/sbin/tona", "/opt/tona/versions/1.0.0/bin/.", "/opt/tona/versions/1.0.0/bin/.."})
        EXPECT(!up::install_root_from_exe(non_release).has_value());

    // Precedence: (1) TONA_INSTALL_DIR, (2) exe-derived root, (3) platform default
    const fs::path rel_exe = "/custom/tona/versions/1.0.0/bin/tona";
    const fs::path cur_exe = "/custom/tona/current/bin/tona";
    const fs::path dev_exe = "/home/u/repo/work/build/engine/tona";
    set_env("TONA_INSTALL_DIR", "/override/root");
    set_env("XDG_DATA_HOME", "/xdg/data");
    set_env("HOME", "/home/u");
#ifdef _WIN32
    const char* app = std::getenv("LOCALAPPDATA");
    const std::string saved_app = app ? app : "";
    set_env("LOCALAPPDATA", "C:/AppData/Local");
#endif
    EXPECT(up::install_root_for(rel_exe) == "/override/root");
    unset_env("TONA_INSTALL_DIR");
    EXPECT(up::install_root_for(rel_exe) == "/custom/tona");
    EXPECT(up::install_root_for(cur_exe) == "/custom/tona");
#ifdef _WIN32
    EXPECT(up::install_root_for(dev_exe) == "C:/AppData/Local/tona");
    unset_env("LOCALAPPDATA");
#endif
    EXPECT(up::install_root_for(dev_exe) == "/xdg/data/tona");
    unset_env("XDG_DATA_HOME");
    EXPECT(up::install_root_for(dev_exe) == "/home/u/.local/share/tona");
#ifdef _WIN32
    if (!saved_app.empty()) set_env("LOCALAPPDATA", saved_app.c_str());
#endif
}

}  // namespace

int main() {
    if (skip_as_root("update_updater")) return 0;
    return run("update_updater", [] {
        test_checks_are_off_by_default();
        test_not_a_release_installation();
        test_enable_check_install();
        test_no_stable_release_yet();
        test_failures_are_reported();
        test_install_failure_leaves_current();
        test_roll_back_key();
        test_second_roll_back_says_nothing_to_roll_back_to();
        test_runs_from_release();
        test_base_url_rules();
        test_environment();
        test_install_root_from_exe_and_precedence();
        test_default_updater_from_environment();
        test_unreadable_state_blocks_switching_on();
        test_install_failure_message();
        test_default_switch_config_no_systemd();
        test_platform_switch_replaces_same_version();
    });
}
