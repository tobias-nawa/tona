// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for same-version platform switching and in-place directory replacement (including locked binaries on
// Windows NTFS where renaming the parent version directory fails while tona.exe is executing).
#ifdef _WIN32
#include <windows.h>
#endif

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "testing/test_support.h"
#include "update/activate.h"
#include "update/fsutil.h"
#include "update/install.h"
#include "update/state.h"
#include "update/tests/update_testkit.h"

using namespace tona::test;
namespace fs = std::filesystem;

namespace {

json make_file_entry(FakeRelease& r, const std::string& platform, const std::string& asset, const std::string& path,
                     const std::string& content) {
    r.assets[asset] = content;
    up::Sha256 h;
    h.update(content.data(), content.size());
    const auto d = h.finish();
    return {{"asset", asset},
            {"path", path},
            {"platform", platform},
            {"size", content.size()},
            {"sha256", up::to_hex(d.data(), d.size())},
            {"mode", "0755"}};
}

FakeRelease make_dual_platform_release(const std::string& version, uint64_t seq, const std::string& plat_a,
                                       const std::string& plat_b) {
    FakeRelease r;
    r.version = version;
    r.seq = seq;
    const std::string srv_a = up::server_path_for(plat_a);
    const std::string srv_b = up::server_path_for(plat_b);
    const std::string cli_a = plat_a.starts_with("windows-") ? "bin/tona.exe" : "bin/tona";
    const std::string cli_b = plat_b.starts_with("windows-") ? "bin/tona.exe" : "bin/tona";
    json files = json::array();
    files.push_back(make_file_entry(r, plat_a, "a-tona-server", srv_a, "server-A-" + std::string(100, 'a')));
    files.push_back(make_file_entry(r, plat_a, "a-tona", cli_a, "cli-A-" + std::string(100, 'a')));
    files.push_back(make_file_entry(r, plat_a, "a-stale.dll", "bin/stale.dll", "stale-A-" + std::string(64, 's')));
    files.push_back(make_file_entry(r, plat_b, "b-tona-server", srv_b, "server-B-" + std::string(100, 'b')));
    files.push_back(make_file_entry(r, plat_b, "b-tona", cli_b, "cli-B-" + std::string(100, 'b')));
    files.push_back(make_file_entry(r, plat_b, "b-helper.dll", "bin/helper.dll", "helper-B-" + std::string(64, 'h')));
    r.manifest = {{"schema", 1},
                  {"product", "tona"},
                  {"version", version},
                  {"seq", seq},
                  {"released", "2026-11-02T10:00:00Z"},
                  {"expires", "2027-05-02T00:00:00Z"},
                  {"commit", std::string(40, 'c')},
                  {"runtime_locks", json::object()},
                  {"severity", "normal"},
                  {"changelog", "Dual-platform release " + version},
                  {"files", files}};
    r.sign(main_key());
    return r;
}

void test_same_version_platform_switch() {
    TempDir dir("install-platform-switch");
    TestServer server;
    up::UpdateEnv env = make_env(server, dir.path());
#ifdef _WIN32
    const std::string plat_a = std::string(up::kPlatformWindowsCuda);
    const std::string plat_b = std::string(up::kPlatformWindowsHip);
    const std::string cli_rel = "bin/tona.exe";
#else
    const std::string plat_a = std::string(up::kPlatformLinux);
    const std::string plat_b = std::string(up::kPlatformLinuxCuda);
    const std::string cli_rel = "bin/tona";
#endif
    const FakeRelease rel = make_dual_platform_release("1.0.0", 10, plat_a, plat_b);
    server.serve_latest(rel);

    env.platform = plat_a;
    const auto check_a = up::check_for_update(env);
    EXPECT(check_a.kind == up::CheckOutcome::Kind::Available);
    const auto out_a = up::install_release(env, check_a.release, {});
    EXPECT(out_a.ok && !out_a.already_installed);
    const fs::path vdir = env.layout.version("1.0.0");
    EXPECT(read_file((vdir / cli_rel).string()) == rel.assets.at("a-tona"));
    EXPECT(fs::exists(vdir / "bin/stale.dll"));

    // Switch to plat_b on the same version 1.0.0; on Windows, hold a running-exe-like read/delete share handle on
    // versions/1.0.0/bin/tona.exe so NTFS refuses to rename versions/1.0.0 and exercises replace_dir_in_place().
    env.platform = plat_b;
    const auto check_b = up::check_for_update(env);
    EXPECT(check_b.kind == up::CheckOutcome::Kind::UpToDate);
#ifdef _WIN32
    HANDLE lock_h = CreateFileW((vdir / cli_rel).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    EXPECT(lock_h != INVALID_HANDLE_VALUE);
#endif
    const auto out_b = up::install_release(env, check_b.release, {});
#ifdef _WIN32
    if (lock_h != INVALID_HANDLE_VALUE) CloseHandle(lock_h);
    up::prune_old_files(vdir);
#endif
    EXPECT(out_b.ok && !out_b.already_installed);
    EXPECT(up::linked_version(env.layout, "current") == "1.0.0");
    EXPECT(up::load_state(env.layout).state.platform == plat_b);
    EXPECT(read_file((vdir / cli_rel).string()) == rel.assets.at("b-tona"));
    EXPECT(read_file((vdir / up::server_path_for(plat_b)).string()) == rel.assets.at("b-tona-server"));
    EXPECT(fs::exists(vdir / "bin/helper.dll") && !fs::exists(vdir / "bin/stale.dll"));
    EXPECT(!fs::exists(vdir / (cli_rel + ".old")));
}

void test_replace_dir_in_place_and_prune_old_files() {
    TempDir dir("install-replace-in-place");
    const fs::path src = dir.path() / "staged";
    const fs::path dest = dir.path() / "versions/1.0.0";
    const fs::path rt_old = dir.path() / "runtime/rocm-old";
    const fs::path rt_new = dir.path() / "runtime/rocm-new";
    fs::create_directories(src / "bin");
    fs::create_directories(dest / "bin");
    fs::create_directories(rt_old);
    fs::create_directories(rt_new);

    std::ofstream(dest / "bin/tona") << "old-tona";
    std::ofstream(dest / "bin/tona.old") << "stale-old-tona";
    std::ofstream(dest / "bin/stale.dll") << "old-only";
    std::ofstream(dest / "manifest.json") << "old-manifest";
    up::set_symlink_atomic("../../runtime/rocm-old", (dest / "lib").string());

    std::ofstream(src / "bin/tona") << "new-tona";
    std::ofstream(src / "bin/helper") << "new-helper";
    std::ofstream(src / "manifest.json") << "new-manifest";
    up::set_symlink_atomic("../../runtime/rocm-new", (src / "lib").string());

    up::replace_dir_in_place(src, dest);

    EXPECT(read_file((dest / "bin/tona").string()) == "new-tona");
    EXPECT(read_file((dest / "bin/helper").string()) == "new-helper");
    EXPECT(read_file((dest / "manifest.json").string()) == "new-manifest");
    EXPECT(!fs::exists(dest / "bin/tona.old") && !fs::exists(dest / "bin/stale.dll"));
    EXPECT(up::read_link((dest / "lib").string()) == "../../runtime/rocm-new");

    // prune_old_files removes leftover *.old files inside dest without traversing symlinks/junctions
    std::ofstream(dest / "bin/leftover.exe.old") << "old";
    std::ofstream(rt_new / "keep.old") << "keep-outside";
    up::prune_old_files(dest);
    EXPECT(!fs::exists(dest / "bin/leftover.exe.old"));
    EXPECT(fs::exists(rt_new / "keep.old"));

    // Symlink/junction as dest is refused
    const fs::path link_dest = dir.path() / "link-dest";
    up::set_symlink_atomic(rt_new.string(), link_dest.string());
    EXPECT(throws([&] { up::replace_dir_in_place(src, link_dest); }));
}

}  // namespace

int main() {
    if (skip_as_root("update_replace")) return 0;
    return run("update_replace", [] {
        test_same_version_platform_switch();
        test_replace_dir_in_place_and_prune_old_files();
    });
}
