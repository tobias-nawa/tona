// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Finish screen after the installation: the rows that show, Space, Enter, and what lands in the profile and on
// "What next". HOME and every folder are below a temporary folder. Usage: test_finish
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>

#include "core/cli_args.h"
#include "core/module.h"
#include "core/release/release_steps.h"
#include "core/service/shell_path.h"
#include "core/win/user_path.h"
#include "setup.h"
#include "testing/test_support.h"
#include "tui.h"
#include "update/tests/update_testkit.h"

namespace in = tona::install;
namespace fs = std::filesystem;
using namespace tona::test;
using ftxui::Event;

namespace {

in::Hardware ref_pc() {
    in::Hardware h;
    h.os = "linux", h.distro = "fedora", h.cpu = "AMD Ryzen 9 9950X", h.cpu_vendor = "AuthenticAMD", h.cpu_family = 26;
    h.avx2 = true, h.avx512 = true, h.avx512_vnni = true;
    h.cores = 16, h.ram_total = static_cast<int64_t>(64e9), h.ram_avail = static_cast<int64_t>(50e9), h.ram_gbs = 72;
    h.kfd_access = true, h.disk_free = static_cast<int64_t>(500e9);
    in::Gpu g;
    g.pci_vendor = 0x1002, g.pci_device = 0x7590, g.vendor = "AMD", g.arch = "gfx1200";
    g.vram_total = static_cast<int64_t>(17.1e9), g.vram_used = static_cast<int64_t>(1.6e9);
    h.gpus = {g};
    return h;
}

// A wizard whose installation just finished, on a PC whose HOME is `home`
std::unique_ptr<in::Wizard> finished(const fs::path& home, bool release, const std::string& path_env) {
    in::Start st;
    st.h = ref_pc();
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.cls);
    st.settings = in::apply_selection(st.recommended, st.selection);
    in::Target t = release ? in::release_target((home / "root").string()) : in::Target{};
    t.repo = (home / "repo").string();
    t.bin_dir = (home / ".local/bin").string();
    auto w = std::make_unique<in::Wizard>(std::move(st), in::Options{}, t);
    in::PathEnv env;
    env.home = home.string(), env.shell = "/bin/zsh", env.path = path_env;
    w->set_path_env(env);
    w->set_agents({});  // not the agents of the machine the test runs on
    w->stage_finished();
    return w;
}

std::string slurp(const fs::path& p) { return read_file(p.string()); }

// The screen without whitespace: a long native path (Windows has no ~) wraps the hint across lines
std::string unwrapped(const std::string& screen) {
    std::string out;
    for (const char c : screen)
        if (c != ' ' && c != '\n') out += c;
    return out;
}

void test_rows_toggle_and_apply() {
    TempDir dir("finish-apply");
    const fs::path& home = dir.path();
    // Windows: the "user PATH" is a file here; no test reads or writes the registry of the machine it runs on
    const fs::path user_path = home / "user-path.txt";
    set_env("TONA_USER_PATH_FILE", user_path.string().c_str());
    auto w = finished(home, true, "/usr/bin");
    std::string screen = w->screen_text();
    EXPECT(screen.starts_with("Tona is installed") && screen.contains("all ") && screen.contains(" steps done"));
#ifdef _WIN32
    EXPECT(screen.contains("Last three things") && screen.contains("[x] Add"));
    EXPECT(screen.contains("your user PATH") && !screen.contains("~/.zshrc"));
    EXPECT(screen.contains(in::user_path_note()));
#else
    EXPECT(screen.contains("Last three things"));
    EXPECT(screen.contains("[x] Add ~/.local/bin to PATH in ~/.zshrc"));
    EXPECT(screen.contains("adds a marked block"));
    EXPECT(!screen.contains("tona uninstall removes it"));
#endif
    EXPECT(screen.contains("[x] Check for updates once a day") && screen.contains("nothing installs without your ok"));
    EXPECT(!fs::exists(home / ".zshrc") && !fs::exists(user_path));  // nothing is written before Enter
    w->press(Event::Character(' '));                                 // switch the PATH row off, then on again
    EXPECT(w->screen_text().contains("[ ] Add"));
    w->press(Event::Character(' '));
    EXPECT(w->screen_text().contains("[x] Add"));
    w->press(Event::ArrowDown);
    EXPECT(w->screen_text().contains("[x] Add the desktop launcher for the Tona app"));  // preselected
    w->press(Event::ArrowDown);
    w->press(Event::Character(' '));  // the update checks off
    EXPECT(w->screen_text().contains("[ ] Check for updates"));
    w->press(Event::Return);
    screen = w->screen_text();
#ifdef _WIN32
    // The step wrote the planned change to the user PATH (here: the file), and no shell profile
    EXPECT(!fs::exists(home / ".zshrc") && slurp(user_path).contains(".local"));
    EXPECT(screen.starts_with("Tona is ready") && !screen.contains("tona setup") && screen.contains("What next"));
    EXPECT(screen.contains("✓ added to your user PATH, open a new terminal"));
#else
    EXPECT(slurp(home / ".zshrc").contains("# >>> tona >>>"));
    EXPECT(screen.starts_with("Tona is ready") && !screen.contains("tona setup"));
    EXPECT(screen.contains("What next") && screen.contains("✓ added to PATH in ~/.zshrc, open a new terminal"));
#endif
    EXPECT(slurp(home / "root/state.json").contains("\"checks\":false"));
    unset_env("TONA_USER_PATH_FILE");
}

// q and Esc on the page do what Enter does: the ticked rows are applied and What next follows
void leave_finish_with(const Event& key, bool path_on) {
    TempDir dir("finish-leave");
    const fs::path& home = dir.path();
    const fs::path user_path = home / "user-path.txt";
    set_env("TONA_USER_PATH_FILE", user_path.string().c_str());
    auto w = finished(home, true, "/usr/bin");
    if (!path_on) w->press(Event::Character(' '));
    w->press(key);
    const std::string screen = w->screen_text();
    EXPECT(screen.contains("What next") && !screen.contains("Last three things"));
#ifdef _WIN32
    EXPECT(fs::exists(user_path) == path_on);
#else
    EXPECT(fs::exists(home / ".zshrc") == path_on);
    if (path_on) EXPECT(slurp(home / ".zshrc").contains("# >>> tona >>>"));
#endif
    EXPECT(slurp(home / "root/state.json").contains("\"checks\":true"));
    unset_env("TONA_USER_PATH_FILE");
}

void test_q_and_esc_apply_the_ticked_rows() {
    leave_finish_with(Event::Character('q'), true);
    leave_finish_with(Event::Escape, true);
    leave_finish_with(Event::Character('q'), false);
    TempDir dir("finish-footer");
    auto w = finished(dir.path(), true, "/usr/bin");
    EXPECT(w->screen_text().contains("Enter/q/Esc apply"));
}

void test_unticked_path_writes_nothing_and_shows_the_hint() {
    TempDir dir("finish-no");
    // a long home (macOS temp folders are): the lines still fit the 80 columns
    const fs::path home = dir.path() / std::string(70, 'h');
    fs::create_directories(home);
    auto w = finished(home, true, "/usr/bin");
    w->press(Event::Character(' '));
    w->press(Event::Return);
    EXPECT(!fs::exists(home / ".zshrc"));
    const std::string screen = w->screen_text();
    EXPECT(unwrapped(screen).contains("isnotinyourPATH."));
#ifdef _WIN32
    EXPECT(unwrapped(screen).contains("EnvironmentVariables") && !screen.contains("fish_add_path"));
#else
    EXPECT(screen.contains("fish_add_path ~/.local/bin"));
#endif
}

// The error of a root open to others: the chmod command is on the screen in full width, however long the path is
void test_failed_step_shows_the_whole_error() {
    TempDir dir("finish-failed");
    const fs::path home = dir.path() / std::string(70, 'h');
    fs::create_directories(home);
    auto w = finished(home, true, "/usr/bin");
    const std::string root = (home / "root").string();
    w->stage_failed("Failed: install root is open to others; run:\n  chmod 700 " + root);
    const std::string screen = w->screen_text();
    EXPECT(screen.contains("install root is open to others; run:"));
    EXPECT(screen.contains("chmod 700"));
    EXPECT(!screen.contains("…"));  // nothing cut
    size_t from = 0;
    while (from < screen.size()) {  // no line wider than the 80 columns (one column per code point here)
        const size_t nl = screen.find('\n', from);
        const size_t end = nl == std::string::npos ? screen.size() : nl;
        size_t cols = 0;
        for (size_t i = from; i < end; i++) cols += (static_cast<unsigned char>(screen[i]) & 0xC0) != 0x80;
        EXPECT(cols <= 80);
        from = end + 1;
    }
}

// A Finish task that fails says why on the Finish page and keeps it; after the fix, Enter goes on to What next
void test_failed_finish_task_shows_its_cause() {
    TempDir dir("finish-task-failed");
    const fs::path& home = dir.path();
    auto w = finished(home, true, "/usr/bin");
#ifdef _WIN32
    std::ofstream(home / "root") << "not a directory";
    w->press(Event::Character(' '));  // PATH off, the update checks stay on
    w->press(Event::Return);
    std::string screen = w->screen_text();
    EXPECT(screen.contains("Last three things") && screen.contains("Failed: ") && screen.contains("not a directory"));
    EXPECT(!screen.contains("What next"));
    fs::remove(home / "root");
#else
    fs::create_directories(home / "root");
    fs::permissions(home / "root", fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec |
                                       fs::perms::others_read | fs::perms::others_exec);
    w->press(Event::Character(' '));  // PATH off, the update checks stay on
    w->press(Event::Return);
    std::string screen = w->screen_text();
    EXPECT(screen.contains("Last three things") && screen.contains("Failed: ") && screen.contains("chmod 700"));
    EXPECT(!screen.contains("What next"));
    fs::permissions(home / "root", fs::perms::owner_all);
#endif
    w->press(Event::Return);
    screen = w->screen_text();
    EXPECT(screen.contains("What next") && !screen.contains("Failed: "));
}

void test_hidden_rows() {
    TempDir dir("finish-hidden");
    const fs::path& home = dir.path();
    // on PATH already: only the update row
    auto on = finished(home, true, "/usr/bin:" + (home / ".local/bin").string());
    std::string screen = on->screen_text();
    EXPECT(screen.contains("Last two things") && !screen.contains("Last three things") &&
           !screen.contains("to PATH in") && screen.contains("[x] Check for updates") &&
           screen.contains("[x] Add the desktop launcher"));
    // not a release: only the PATH row
    auto checkout = finished(home, false, "/usr/bin");
    screen = checkout->screen_text();
    EXPECT(screen.contains("to PATH in") && !screen.contains("Check for updates"));
    // neither row: no Finish screen, What next at once
    auto none = finished(home, false, "/usr/bin:" + (home / ".local/bin").string());
    screen = none->screen_text();
    EXPECT(!screen.contains("Last two things") && !screen.contains("One last thing") && screen.contains("What next"));
}

#ifdef __linux__
// The launcher is a row of its own: ticked at first, written below the home of the PC on Enter, and left out when
// unticked
void test_launcher_row() {
    for (const bool on : {true, false}) {
        TempDir dir(on ? "finish-launcher-on" : "finish-launcher-off");
        const fs::path& home = dir.path();
        auto w = finished(home, true, "/usr/bin:" + (home / ".local/bin").string());  // PATH row hidden
        EXPECT(w->screen_text().contains("[x] Add the desktop launcher for the Tona app"));
        EXPECT(w->screen_text().contains("~/.local/share/applications/tona.desktop"));
        EXPECT(!w->screen_text().contains("tona uninstall removes it"));
        EXPECT(!fs::exists(home / ".local/share/applications/tona.desktop"));  // nothing before Enter
        if (!on) w->press(Event::Character(' '));
        EXPECT(w->screen_text().contains(on ? "[x] Add the desktop" : "[ ] Add the desktop"));
        w->press(Event::Return);
        EXPECT(w->screen_text().contains("What next"));
        EXPECT(fs::exists(home / ".local/share/applications/tona.desktop") == on);
        EXPECT(w->settings().desktop_launcher == on);
    }
}

// --no-launcher: no launcher step in the plan the setup runs without questions; the default has it
void test_launcher_flag() {
    const in::Target t = in::release_target("/tmp/none");
    in::Settings s;
    in::PathEnv env;
    env.home = "/home/x", env.path = "/usr/bin:/home/x/.local/bin";
    const auto has_launcher = [&](const in::Settings& st) {
        for (const in::Step& step : in::finish_steps(st, t, env))
            if (step.title.starts_with("Desktop app launcher")) return true;
        return false;
    };
    EXPECT(has_launcher(s));
    s.desktop_launcher = false;
    EXPECT(!has_launcher(s));
    in::Options o;
    std::string error;
    const char* argv[] = {"tona setup", "--no-launcher", "--yes"};
    EXPECT(in::parse_args(3, argv, o, error) && o.no_launcher);
    for (const in::Step& step : in::plan_release_steps({}, s, t, {})) EXPECT(!step.title.starts_with("Desktop app"));
}
#endif

#ifdef __linux__
// The phone app helper (tona-agent) is a row of its own where the release has it: ticked at first, absent without
// the binary, and a step that enables or disables it only on Enter
void test_phone_login_row_and_step() {
    TempDir dir("finish-phone");
    const fs::path& home = dir.path();
    const std::string path_env = "/usr/bin:" + (home / ".local/bin").string();  // PATH row hidden
    auto without = finished(home, true, path_env);
    EXPECT(!without->screen_text().contains("background helper"));
    fs::create_directories(home / "root/current/bin");
    std::ofstream(home / "root/current/bin/tona-agent") << "#!/bin/sh\n";
    auto with = finished(home, true, path_env);
    EXPECT(with->screen_text().contains("[x] Start the background helper at every login"));
    EXPECT(with->screen_text().contains("Last three things"));
    with->press(Event::ArrowDown);
    with->press(Event::Character(' '));
    EXPECT(with->screen_text().contains("[ ] Start the background helper at every login"));

    const in::Target t = in::release_target((home / "root").string());
    in::Settings s;
    in::PathEnv env;
    env.home = home.string(), env.path = path_env;
    const auto title_of = [&](const in::Settings& st) {
        for (const in::Step& step : in::finish_steps(st, t, env))
            if (step.title.contains("background helper")) return step.title;
        return std::string();
    };
    EXPECT(title_of(s).starts_with("Start the background helper at every login"));
    s.phone_login = false;
    EXPECT(title_of(s) == "No background helper at login");
    in::Options o;
    std::string error;
    const char* argv[] = {"tona setup", "--no-phone-app", "--yes"};
    EXPECT(in::parse_args(3, argv, o, error) && o.no_phone_app);
    EXPECT(std::string(in::kUsageDev).contains("drafter"));  // --model-from says what happens to the drafter
}
#endif

// A long Windows bin_dir (no ~ shortening) wraps across lines on What next instead of clipping at column 80
void test_windows_long_path_hint_wraps() {
    TempDir dir("finish-win-wrap");
    // below a deep temporary folder as the one of macOS (/var/folders/xx/<28 characters>/T/...)
    const fs::path home = dir.path() / "var/folders/zz/abcdefghijklmnopqrstuvwxyz01/T" / std::string(70, 'h');
    fs::create_directories(home);
    in::Start st;
    st.h = ref_pc(), st.module = in::find_module(st.h), st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h), st.selection = in::default_selection(st.match.cls);
    st.settings = in::apply_selection(st.recommended, st.selection);
    in::Target t = in::release_target((home / "root").string());
    t.windows = true, t.repo = (home / "repo").string(), t.bin_dir = (home / ".local/bin").string();
    auto w = std::make_unique<in::Wizard>(std::move(st), in::Options{}, t);
    in::PathEnv env;
    env.home = home.string(), env.path = "/usr/bin";
    w->set_path_env(env);
    // The fullest last page: with no agent (two lines) and with all four (four rows), the hint and the two
    // addresses under it stay inside the 24 rows
    for (const std::vector<std::string>& agents :
         {std::vector<std::string>{}, std::vector<std::string>{"claude", "opencode", "junie", "pi"}}) {
        w->set_agents(agents);
        w->stage_finished();
        w->press(Event::Character(' '));
        w->press(Event::Return);
        const std::string screen = w->screen_text();
        EXPECT(unwrapped(screen).contains("isnotinyourPATH."));
        EXPECT(unwrapped(screen).contains("EnvironmentVariables") && !screen.contains("fish_add_path"));
        EXPECT(screen.contains("open the control center") && screen.contains("Enter finish"));
    }
}

void write_fake_repo(const fs::path& dir, bool with_justfile = true) {
    fs::create_directories(dir / "engine");
    fs::create_directories(dir / "toolchain");
    if (with_justfile) std::ofstream(dir / "justfile") << "# fake\n";
    std::ofstream(dir / "engine/CMakeLists.txt") << "# fake\n";
    std::ofstream(dir / "toolchain/models.toml") << "# fake\n";
}

// find_setup_repo must ignore untrusted current_path(), release builds, and release installs under versions/.
void test_find_setup_repo_ignores_cwd_and_release() {
    TempDir dir("setup-find-repo");
    const fs::path untrusted_cwd = dir.path() / "untrusted";
    write_fake_repo(untrusted_cwd);

    const fs::path elsewhere_exe = dir.path() / "bin" / "tona";
    fs::create_directories(elsewhere_exe.parent_path());
    const fs::path install_root = dir.path() / "install";

    const fs::path prev_cwd = fs::current_path();
    fs::current_path(untrusted_cwd);
    const std::string from_elsewhere = in::find_setup_repo(elsewhere_exe.string(), install_root.string(), false);
    fs::current_path(prev_cwd);
    EXPECT(from_elsewhere.empty());

    // Valid checkout above exe_path is found for non-release builds, rejected for release builds
    const fs::path checkout = dir.path() / "checkout";
    write_fake_repo(checkout);
    const fs::path checkout_exe = checkout / "work/build/engine/tona";
    fs::create_directories(checkout_exe.parent_path());
    EXPECT(in::find_setup_repo(checkout_exe.string(), install_root.string(), false) == checkout.string());
    EXPECT(in::find_setup_repo(checkout_exe.string(), install_root.string(), true).empty());

    // Missing justfile is not accepted as a repo
    const fs::path partial = dir.path() / "partial";
    write_fake_repo(partial, false);
    const fs::path partial_exe = partial / "bin/tona";
    fs::create_directories(partial_exe.parent_path());
    EXPECT(in::find_setup_repo(partial_exe.string(), install_root.string(), false).empty());

    // A release binary under <install_root>/versions/ or current/ never walks upward even if an ancestor looks like a
    // repo, including when install_root is empty or points elsewhere (custom --install-dir without TONA_INSTALL_DIR).
    write_fake_repo(dir.path());
    const fs::path rel_exe = install_root / "versions/1.0.0/bin/tona";
    const fs::path cur_exe = install_root / "current/bin/tona";
    fs::create_directories(rel_exe.parent_path());
    fs::create_directories(cur_exe.parent_path());
    EXPECT(in::find_setup_repo(rel_exe.string(), install_root.string(), false).empty());
    EXPECT(in::find_setup_repo(rel_exe.string(), "", false).empty());
    EXPECT(in::find_setup_repo(cur_exe.string(), "", false).empty());
}

// Rendering the wizard header and step list concurrently with run_install_steps must be race-free.
void test_wizard_concurrent_install_render() {
    TempDir dir("finish-concurrent");
    const fs::path& home = dir.path();
    in::Start st;
    st.h = ref_pc();
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.cls);
    st.settings = in::apply_selection(st.recommended, st.selection);
    in::Target t = in::release_target((home / "root").string());
    t.bin_dir = (home / ".local/bin").string();
    in::Wizard w(std::move(st), in::Options{}, t);
    in::PathEnv env;
    env.home = home.string(), env.shell = "/bin/zsh", env.path = "/usr/bin:" + t.bin_dir;
    w.set_path_env(env);
    w.set_step_runner([](const in::Step&, const std::string&, const in::LineFn& out) {
        out("running step");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return 0;
    });
    w.press(Event::Return);          // Step 1 -> Step 2
    w.press(Event::Character(' '));  // Inkling off: its terms would ask for a licence page first
    w.press(Event::Return);          // Step 2 -> start_install()
    bool saw_setting_up = false;
    for (int iter = 0; iter < 500; ++iter) {
        const std::string screen = w.screen_text();
        if (screen.starts_with("Setting up Tona")) saw_setting_up = true;
        if (screen.starts_with("Tona is installed") || screen.starts_with("Tona is ready")) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    w.wait_installed();
    const std::string final_screen = w.screen_text();
    EXPECT(saw_setting_up || final_screen.starts_with("Tona is installed") ||
           final_screen.starts_with("Tona is ready"));
    EXPECT(final_screen.starts_with("Tona is installed") || final_screen.starts_with("Tona is ready"));
}

}  // namespace

int main() {
    // Every test of this file runs with a file as the user PATH of Windows, never the registry
    TempDir user_path_dir("finish-user-path");
    set_env("TONA_USER_PATH_FILE", (user_path_dir.path() / "user-path.txt").string().c_str());
    test_failed_finish_task_shows_its_cause();
    return run("finish", [] {
        test_rows_toggle_and_apply();
        test_q_and_esc_apply_the_ticked_rows();
        test_unticked_path_writes_nothing_and_shows_the_hint();
        test_windows_long_path_hint_wraps();
        test_failed_step_shows_the_whole_error();
        test_hidden_rows();
#ifdef __linux__
        test_launcher_row();
        test_launcher_flag();
        test_phone_login_row_and_step();
#endif
        test_find_setup_repo_ignores_cwd_and_release();
        test_wizard_concurrent_install_render();
        return 0;
    });
}
