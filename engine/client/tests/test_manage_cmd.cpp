// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for release root path normalization and `tona uninstall` symlink cleanup with trailing/unnormalized paths.
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <thread>

#include "client/commands/manage_cmd.h"
#include "client/control.h"
#include "client/env.h"
#include "client/tests/client_testkit.h"
#include "core/catalog.h"
#include "core/config.h"
#include "core/sys.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace {

struct NoopControl : Control {
    std::string start() override { return ""; }
    std::string stop() override { return ""; }
    std::string restart() override { return ""; }
    std::string download(const std::string&, const std::string&, const LineFn&) override { return ""; }
    std::string remove(const std::string&) override { return ""; }
};

struct HomeGuard {
    std::optional<std::string> old_home;
    explicit HomeGuard(const fs::path& fake_home) {
        if (const char* v = std::getenv("HOME")) old_home = v;
        set_home(fake_home);
    }
    ~HomeGuard() {
        if (old_home)
            set_env("HOME", old_home->c_str());
        else
            unset_env("HOME");
    }
    HomeGuard(const HomeGuard&) = delete;
    HomeGuard& operator=(const HomeGuard&) = delete;
};

void test_release_root_normalization() {
    EXPECT(Env::for_release("").root.empty());
    EXPECT(Env::for_release("/").root == "/");
    EXPECT(Env::for_release("/.").root == "/");
    EXPECT(Env::for_release("/opt/tona/").root == "/opt/tona");
    EXPECT(Env::for_release("/opt/tona///").root == "/opt/tona");
    EXPECT(Env::for_release("/opt/./tona/sub/../").root == "/opt/tona");
    const Env e = Env::for_release("/opt/tona/");
    EXPECT(e.models_dir == "/opt/tona/models" || !e.models_dir.contains("//"));
    EXPECT(e.cache_dir == "/opt/tona/prompt-cache" || !e.cache_dir.contains("//"));
}

#ifndef _WIN32
void test_uninstall_removes_links_with_trailing_slash_root() {
    NoopControl ctl;
    // Via Env::for_release with trailing slash (simulating TONA_INSTALL_DIR=/path/to/tona/)
    {
        TempDir dir("manage-trailing-slash");
        const fs::path fake_home = dir.path() / "home";
        const fs::path root = dir.path() / "root";
        const fs::path bin = fake_home / ".local/bin";
        const fs::path external = dir.path() / "other/tona-agent";
        fs::create_directories(root / "versions/0.0.1/bin");
        fs::create_directories(bin);
        const HomeGuard guard(fake_home);
        fs::create_symlink(root / "current/bin/tona", bin / "tona");
        fs::create_symlink(root / "current/bin/tona-app", bin / "tona-app");
        fs::create_symlink(external, bin / "tona-agent");

        Env env = Env::for_release(root.string() + "/");
        env.macos = true;
        env.no_systemd = true;
        env.port = 1;
        env.state_dir = (dir.path() / "state").string();
        env.conf = (dir.path() / "cfg/tona.conf").string();
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
        EXPECT(!fs::is_symlink(bin / "tona") && !fs::is_symlink(bin / "tona-app"));
        EXPECT(fs::is_symlink(bin / "tona-agent") && fs::read_symlink(bin / "tona-agent") == external);
    }
    // Even if env.root itself is unnormalized with trailing slash and dot segments, path_inside_root still matches
    {
        TempDir dir("manage-unnormalized-root");
        const fs::path fake_home = dir.path() / "home";
        const fs::path root = dir.path() / "root";
        const fs::path bin = fake_home / ".local/bin";
        fs::create_directories(root / "versions/0.0.1/bin");
        fs::create_directories(bin);
        const HomeGuard guard(fake_home);
        for (const char* name : {"tona", "tona-app", "tona-agent"})
            fs::create_symlink(root / "current/bin" / name, bin / name);

        Env env = Env::for_release(root.string());
        env.root = root.string() + "/./";
        env.macos = true;
        env.no_systemd = true;
        env.port = 1;
        env.state_dir = (dir.path() / "state").string();
        env.conf = (dir.path() / "cfg/tona.conf").string();
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
        EXPECT(!fs::is_symlink(bin / "tona") && !fs::is_symlink(bin / "tona-app") &&
               !fs::is_symlink(bin / "tona-agent"));
    }
}
#endif

void test_env_detect_for_custom_install_dir() {
    TempDir dir("env-detect-custom");
    const fs::path fake_home = dir.path() / "home";
    const fs::path custom_root = dir.path() / "custom/tona";
    const fs::path override_root = dir.path() / "override/tona";
    const fs::path checkout = dir.path() / "repo";
    fs::create_directories(fake_home);
    fs::create_directories(custom_root / "versions/1.0.0/bin");
    fs::create_directories(checkout / "engine");
    fs::create_directories(checkout / "work/build/engine");
    std::ofstream(checkout / "justfile") << "# fake\n";
    std::ofstream(checkout / "engine/CMakeLists.txt") << "# fake\n";
    // Also place fake repo markers above custom_root to verify release binaries never walk upward
    fs::create_directories(dir.path() / "engine");
    std::ofstream(dir.path() / "justfile") << "# decoy\n";
    std::ofstream(dir.path() / "engine/CMakeLists.txt") << "# decoy\n";

    const HomeGuard guard(fake_home);
    unset_env("TONA_INSTALL_DIR");
    unset_env("XDG_DATA_HOME");

    // Release exe inside custom install dir derives root without TONA_INSTALL_DIR
    const Env rel = Env::detect_for((custom_root / "versions/1.0.0/bin/tona").string());
    EXPECT(rel.release && rel.root == custom_root.generic_string());
    EXPECT(rel.models_dir == custom_root.generic_string() + "/models");
    EXPECT(rel.cache_dir == custom_root.generic_string() + "/prompt-cache");

    // current/bin/tona also resolves to custom_root
    const Env cur = Env::detect_for((custom_root / "current/bin/tona").string());
    EXPECT(cur.release && cur.root == custom_root.generic_string());

    // TONA_INSTALL_DIR overrides exe-derived root
    set_env("TONA_INSTALL_DIR", override_root.string().c_str());
    const Env ovr = Env::detect_for((custom_root / "versions/1.0.0/bin/tona").string());
    EXPECT(ovr.release && ovr.root == override_root.generic_string());
    unset_env("TONA_INSTALL_DIR");

    // Checkout exe resolves to checkout, not release
    const Env dev = Env::detect_for((checkout / "work/build/engine/tona").string());
    EXPECT(!dev.release && dev.repo == checkout.string());

    // Non-release exe outside any checkout falls back to platform default
    const Env lone = Env::detect_for("/usr/local/bin/tona");
    EXPECT(lone.release);
#ifndef _WIN32
    EXPECT(lone.root == (fake_home / ".local/share/tona").generic_string());
#endif
}

void test_uninstall_preserves_root_models_when_models_dir_is_external() {
    TempDir dir("manage-external-models");
    const fs::path fake_home = dir.path() / "home";
    const fs::path root = dir.path() / "install";
    const fs::path ext_models = dir.path() / "external-models";
    fs::create_directories(fake_home);
    fs::create_directories(root / "versions/0.0.1/bin");
    fs::create_directories(root / "models");
    fs::create_directories(ext_models);
    std::ofstream(root / "models/local.gguf") << "local-model";
    std::ofstream(ext_models / "external.gguf") << "external-model";

    const HomeGuard guard(fake_home);
    Env env = Env::for_release(root.string());
    env.models_dir = ext_models.string();
    env.macos = true;
    env.no_systemd = true;
    env.port = 1;
    env.state_dir = (dir.path() / "state").string();
    env.conf = (dir.path() / "cfg/tona.conf").string();
    NoopControl ctl;
    std::ostringstream out, err;
    Io io{&out, &err, nullptr};
    EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
    EXPECT(!fs::exists(root / "versions"));
    EXPECT(fs::exists(root / "models/local.gguf"));
    EXPECT(fs::exists(ext_models / "external.gguf"));
}

void test_uninstall_models_prompt_warns_about_removal() {
    TempDir dir("manage-models-prompt");
    const fs::path root = dir.path() / "install";
    fs::create_directories(root / "versions/0.0.1/bin");
    fs::create_directories(root / "models");
    std::ofstream(root / "models/m.gguf") << "model-data";

    Env env = Env::for_release(root.string());
    env.macos = true;
    env.no_systemd = true;
    env.port = 1;
    env.state_dir = (dir.path() / "state").string();
    env.conf = (dir.path() / "cfg/tona.conf").string();
    NoopControl ctl;
    const std::string expected_warn = "App data stays; models in " + env.models_dir + " will be removed.";

    // Non-interactive `tona uninstall --models` must warn that models will be removed, never promise they stay
    {
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_uninstall(env, ctl, {"--models"}, io) == kExitNeedsConfirm);
        EXPECT(!err.str().contains("App data and models stay."));
        EXPECT(err.str().contains(expected_warn));
        EXPECT(fs::exists(root / "models/m.gguf"));
    }

    // Interactive `tona uninstall --models` must pass the same accurate warning to the confirmation prompt
    {
        std::ostringstream out, err;
        std::string asked;
        Io io{&out, &err, [&](const std::string& q) {
                  asked = q;
                  return false;
              }};
        EXPECT(run_uninstall(env, ctl, {"--models"}, io) == kExitOk);
        EXPECT(!asked.contains("App data and models stay."));
        EXPECT(asked.contains(expected_warn));
        EXPECT(fs::exists(root / "models/m.gguf"));
    }

    // Without `--models`, the prompt still reports that app data and models stay
    {
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_uninstall(env, ctl, {}, io) == kExitNeedsConfirm);
        EXPECT(err.str().contains("App data and models stay."));
    }
}

void mark_catalog_folder(const fs::path& models, const std::string& id) {
    fs::create_directories(models / id);
    std::ofstream(models / id / "weights.gguf") << "w";
    std::ofstream(models / id / "weights.gguf.sha256ok") << "{}";
}

Env uninstall_env(const fs::path& base, const fs::path& root, const std::string& models) {
    Env env = Env::for_release(root.string());
    env.models_dir = models;
    env.macos = true;
    env.no_systemd = true;
    env.port = 1;
    env.state_dir = (base / "state").string();
    env.conf = (base / "cfg/tona.conf").string();
    return env;
}

void test_uninstall_models_removes_only_owned_catalog_folders() {
    TempDir dir("manage-shared-models");
    const fs::path fake_home = dir.path() / "home";
    const fs::path root = dir.path() / "install";
    const fs::path shared = dir.path() / "shared-models";
    const fs::path source = dir.path() / "download-source";
    fs::create_directories(fake_home);
    fs::create_directories(root / "versions/0.0.1/bin");
    fs::create_directories(source);
    const std::string id = tona::install::embedded_catalog().front().id;
    mark_catalog_folder(shared, id);
    fs::create_directories(shared / "my-own-folder");
    std::ofstream(shared / "notes.txt") << "foreign";
    std::ofstream(source / "src.gguf") << "source";
#ifndef _WIN32
    fs::create_symlink(source / "src.gguf", shared / id / "linked.gguf");  // like --model-from
#endif
    // A catalog id folder without Tona's marks is somebody else's
    const std::string other = tona::install::embedded_catalog().back().id;
    EXPECT(other != id);
    fs::create_directories(shared / other);
    std::ofstream(shared / other / "keep.gguf") << "mine";

    const HomeGuard guard(fake_home);
    Env env = uninstall_env(dir.path(), root, shared.string());
    NoopControl ctl;
    std::ostringstream out, err;
    Io io{&out, &err, nullptr};
    EXPECT(run_uninstall(env, ctl, {"--yes", "--models"}, io) == kExitOk);
    EXPECT(!fs::exists(shared / id));
    EXPECT(fs::exists(source / "src.gguf"));
    EXPECT(fs::exists(shared / "notes.txt"));
    EXPECT(fs::exists(shared / "my-own-folder"));
    EXPECT(fs::exists(shared / other / "keep.gguf"));

    // Nothing foreign left: the empty models folder goes too
    TempDir dir2("manage-own-models");
    const fs::path only = dir2.path() / "models";
    fs::create_directories(dir2.path() / "install/versions/0.0.1/bin");
    mark_catalog_folder(only, id);
    Env env2 = uninstall_env(dir2.path(), dir2.path() / "install", only.string());
    std::ostringstream out2, err2;
    Io io2{&out2, &err2, nullptr};
    EXPECT(run_uninstall(env2, ctl, {"--yes", "--models"}, io2) == kExitOk);
    EXPECT(!fs::exists(only));
}

void test_uninstall_keeps_models_stored_in_the_install_root() {
    TempDir dir("manage-models-in-root");
    const fs::path fake_home = dir.path() / "home";
    const fs::path root = dir.path() / "install";
    fs::create_directories(fake_home);
    fs::create_directories(root / "versions/0.0.1/bin");
    const std::string id = tona::install::embedded_catalog().front().id;
    mark_catalog_folder(root, id);
    const HomeGuard guard(fake_home);
    Env env = uninstall_env(dir.path(), root, root.string());
    NoopControl ctl;
    std::ostringstream out, err;
    Io io{&out, &err, nullptr};
    EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
    EXPECT(!fs::exists(root / "versions"));
    EXPECT(fs::exists(root / id / "weights.gguf"));
}

#ifndef _WIN32
// Runs the copy and returns once the child runs it: spawn_detached returns after fork, and until execve the child still
// has the test's name
uint32_t run_copy(const fs::path& exe) {
    const uint32_t pid = tona::install::spawn_detached({exe.string(), "300"}, {}, "/dev/null");
    const fs::path want = fs::canonical(exe);
    for (int i = 0; pid != 0 && i < 500; i++) {  // 5 s, far above an exec even under coverage instrumentation
        std::error_code ec;
        const std::string runs = tona::install::process_path(pid);
        if (!runs.empty() && fs::equivalent(runs, want, ec)) return pid;
        if (!tona::install::process_alive(pid)) return pid;  // killed at exec: the caller sees it at once
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return pid;
}

// A copy of `sleep` under the given program name: a process that tona-app would look like to `pgrep -x`
uint32_t start_fake_program(const fs::path& exe) {
    const auto sleep_exe = tona::install::which("sleep");
    if (!sleep_exe) return 0;
    fs::create_directories(exe.parent_path());
    fs::copy_file(*sleep_exe, exe, fs::copy_options::overwrite_existing);
    uint32_t pid = run_copy(exe);
#ifdef __APPLE__
    // macOS 27 kills a copy of a system binary at exec (SIGKILL, code signature); an ad-hoc signature lets it run.
    // Only then: on older macOS the plain copy runs, and the signed one did not
    if (pid != 0 && !tona::install::process_alive(pid)) {
        tona::install::run("codesign -f -s - '" + exe.string() + "' 2>/dev/null");
        pid = run_copy(exe);
    }
#endif
    return pid;
}

// `tona uninstall` ends the tona-app of this installation (not one of another folder), leaves no empty root behind,
// and names the models folder only when it exists
void test_uninstall_stops_app_and_leaves_no_empty_folders() {
    TempDir dir("manage-stops-app");
    const fs::path fake_home = dir.path() / "home";
    const fs::path root = dir.path() / "install";
    fs::create_directories(fake_home);
    fs::create_directories(root / "versions/0.0.1/bin");
    const uint32_t ours = start_fake_program(root / "versions/0.0.1/bin/tona-app");
    const uint32_t other = start_fake_program(dir.path() / "elsewhere/tona-app");
    // The `tona app` wrapper waits on tona-app from inside the installation; one of another folder is not ours
    const uint32_t wrapper = start_fake_program(root / "versions/0.0.1/bin/tona");
    const uint32_t other_wrapper = start_fake_program(dir.path() / "elsewhere/tona");
    EXPECT(ours != 0 && other != 0 && wrapper != 0 && other_wrapper != 0);
    fs::create_directories(dir.path() / "cfg");
    std::ofstream(dir.path() / "cfg/tona.conf") << "TONA_PORT=1\n";
    const HomeGuard guard(fake_home);
    Env env = uninstall_env(dir.path(), root, (root / "models").string());
    NoopControl ctl;
    std::ostringstream out, err;
    Io io{&out, &err, nullptr};
    EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
    EXPECT(!tona::install::process_alive(ours) && !tona::install::process_alive(wrapper));
    EXPECT(tona::install::process_alive(other) && tona::install::process_alive(other_wrapper));
    EXPECT(has(out.str(), "tona-app: stopped") && has(out.str(), "tona: stopped"));
    EXPECT(has(out.str(), "(the settings and the API key)"));
    EXPECT(!fs::exists(root));
    EXPECT(!has(out.str(), "the models stay"));
    tona::install::terminate_process(other, 5000);
    tona::install::terminate_process(other_wrapper, 5000);
}

// The safety copy of a backup restore is user data: it stays and the summary says where. The engine's cache goes.
void test_uninstall_keeps_restore_copies_and_removes_the_cache() {
    TempDir dir("manage-restore-copy");
    const fs::path root = dir.path() / "install";
    const fs::path copy = root / "app.pre-restore-20261201-101500";
    fs::create_directories(root / "versions/0.0.1/bin");
    fs::create_directories(copy);
    std::ofstream(copy / "notes.db") << "user data";
    fs::create_directories(dir.path() / "cache/tona/tuning");
    set_env("XDG_CACHE_HOME", (dir.path() / "cache").string().c_str());
    const HomeGuard guard(dir.path() / "home");
    Env env = uninstall_env(dir.path(), root, (root / "models").string());
    NoopControl ctl;
    std::ostringstream out, err;
    Io io{&out, &err, nullptr};
    const int rc = run_uninstall(env, ctl, {"--yes"}, io);
    unset_env("XDG_CACHE_HOME");
    EXPECT(rc == kExitOk);
    EXPECT(fs::exists(copy / "notes.db"));
    EXPECT(has(out.str(), "restore safety copy stays in " + copy.string()));
    EXPECT(!fs::exists(root / "versions"));
    EXPECT(!fs::exists(dir.path() / "cache/tona"));
}

void test_uninstall_names_an_existing_models_folder() {
    TempDir dir("manage-models-line");
    const fs::path root = dir.path() / "install";
    fs::create_directories(root / "versions/0.0.1/bin");
    fs::create_directories(root / "models");
    std::ofstream(root / "models/m.gguf") << "model-data";
    const HomeGuard guard(dir.path() / "home");
    Env env = uninstall_env(dir.path(), root, (root / "models").string());
    NoopControl ctl;
    std::ostringstream out, err;
    Io io{&out, &err, nullptr};
    EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
    EXPECT(has(out.str(), "the models stay in " + (root / "models").string()));
    EXPECT(fs::exists(root / "models/m.gguf"));
}
#endif

#ifdef _WIN32
// A copy of ping.exe under the given program name that runs for 5 minutes: what a running tona-app looks like to the
// process list
uint32_t start_fake_program(const fs::path& exe) {
    const auto ping = tona::install::win_system_exe("ping.exe");
    if (!ping) return 0;
    fs::create_directories(exe.parent_path());
    fs::copy_file(*ping, exe, fs::copy_options::overwrite_existing);
    const uint32_t pid = tona::install::spawn_detached({exe.string(), "-n", "300", "127.0.0.1"}, {}, "NUL");
    for (int i = 0; pid != 0 && i < 500; i++) {  // until the process runs the copy, not the starter
        if (!tona::install::process_path(pid).empty() || !tona::install::process_alive(pid)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return pid;
}
#endif

// The programs of this installation end, whatever their name case; the same names from another folder stay. This
// process is called "tona" on no platform here, and must not be ended either way.
void test_end_installation_programs_ends_only_ours() {
    TempDir dir("manage-end-programs");
    const fs::path root = dir.path() / "install";
#ifdef _WIN32
    const char* ext = ".exe";
#else
    const char* ext = "";
#endif
    fs::create_directories(root / "versions/0.0.1/bin");
    const uint32_t app = start_fake_program(root / "versions/0.0.1/bin" / (std::string("tona-app") + ext));
    const uint32_t wrapper = start_fake_program(root / "versions/0.0.1/bin" / (std::string("tona") + ext));
    const uint32_t other = start_fake_program(dir.path() / "elsewhere" / (std::string("tona-app") + ext));
    EXPECT(app != 0 && wrapper != 0 && other != 0);
    Env env = uninstall_env(dir.path(), root, (root / "models").string());
    std::ostringstream out;
    end_installation_programs(env, out);
    EXPECT(!tona::install::process_alive(app) && !tona::install::process_alive(wrapper));
    EXPECT(tona::install::process_alive(other));
    EXPECT(has(out.str(), "tona-app: stopped") && has(out.str(), "tona: stopped"));
    EXPECT(tona::install::process_alive(tona::install::current_pid()));
    tona::install::terminate_process(other, 5000);
}

}  // namespace

int main() {
    return run("manage_cmd", [] {
        test_release_root_normalization();
        test_env_detect_for_custom_install_dir();
        test_uninstall_preserves_root_models_when_models_dir_is_external();
        test_uninstall_models_prompt_warns_about_removal();
        test_uninstall_models_removes_only_owned_catalog_folders();
        test_uninstall_keeps_models_stored_in_the_install_root();
        test_end_installation_programs_ends_only_ours();
#ifndef _WIN32
        test_uninstall_removes_links_with_trailing_slash_root();
        test_uninstall_stops_app_and_leaves_no_empty_folders();
        test_uninstall_names_an_existing_models_folder();
        test_uninstall_keeps_restore_copies_and_removes_the_cache();
#endif
    });
}
