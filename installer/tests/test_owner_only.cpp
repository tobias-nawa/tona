// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The key file is readable only by the user's account (an explicit ACL on Windows, mode 0600 elsewhere), and the paths
// in the plan are written in the separators of the platform. Nothing leaves the temporary folder.
#include <algorithm>
#include <filesystem>
#include <string>

#ifndef _WIN32
#include <unistd.h>
#endif

#include "core/flow.h"
#include "core/release_steps.h"
#include "core/sys.h"
#include "core/win/owner_only.h"
#include "testing/test_support.h"

namespace in = tona::install;
namespace fs = std::filesystem;
using namespace tona::test;

namespace {

void test_the_key_file_is_owner_only() {
    TempDir dir("owner-only");
    const std::string key = (dir.path() / "config" / "api-key").string();
    EXPECT(in::ensure_api_key(key).empty());
    EXPECT(fs::exists(key) && fs::file_size(key) == 64);
    EXPECT(in::is_owner_only(key));
    EXPECT(in::ensure_api_key(key).empty() && in::is_owner_only(key));  // a second run keeps the key and the protection
    const std::string other = (dir.path() / "other").string();
    EXPECT(in::write_atomic(other, "x", 0644).empty());
    EXPECT(!in::is_owner_only(other));  // an ordinary file is not
    EXPECT(in::make_owner_only(other).empty() && in::is_owner_only(other));
}

void test_the_plan_says_how_the_key_is_protected_and_writes_native_paths() {
    TempDir dir("owner-only-plan");
    in::Target t = in::release_target((dir.path() / "root").string());
    t.windows = true;
    in::Settings s;
    s.model = "coder-iq1_m";
    s.api_key = true;
    const auto steps = in::plan_release_steps({}, s, t, {});
    const auto find = [&](const std::string& title) {
        return std::find_if(steps.begin(), steps.end(),
                            [&](const in::Step& st) { return st.title.starts_with(title); });
    };
    const auto key = find("API key");
    EXPECT(key != steps.end() && key->cmd.contains(in::owner_only_text()));
#ifdef _WIN32
    EXPECT(in::owner_only_text() == "readable only by your account");
    // Windows shows backslashes only
    for (const char* title : {"API key", "Settings for the command tona"}) {
        const auto st = find(title);
        EXPECT(st != steps.end());
        if (st != steps.end()) EXPECT(!st->cmd.contains('/') && !st->title.contains('/'));
    }
    const auto release = find("Fetch the signed release");
    EXPECT(release != steps.end() && !release->title.contains('/'));
#else
    EXPECT(in::owner_only_text() == "mode 0600");
#endif
}

// #1517: a plan lists only steps that do something: no key step when no key is needed
void test_no_key_step_without_a_key() {
    TempDir dir("no-key-step");
    in::Target t = in::release_target((dir.path() / "root").string());
    in::Settings s;
    s.model = "coder-iq1_m", s.api_key = false, s.network = false;
    const auto has_key = [&](const in::Settings& x) {
        const auto steps = in::plan_release_steps({}, x, t, {});
        return std::any_of(steps.begin(), steps.end(),
                           [](const in::Step& st) { return st.title.starts_with("API key"); });
    };
    EXPECT(!has_key(s));
    s.api_key = true;
    EXPECT(has_key(s));
    s.api_key = false, s.network = true;  // LAN access always needs the key
    EXPECT(has_key(s));
}

// A folder that cannot be written gives the system's words, not a bare "cannot create"
void test_a_write_in_a_read_only_folder_names_the_reason() {
#ifndef _WIN32
    if (::geteuid() == 0) return;  // root ignores the folder mode, so nothing is refused
    TempDir dir("write-atomic-reason");
    const fs::path locked = dir.path() / "locked";
    fs::create_directories(locked);
    fs::permissions(locked, fs::perms::owner_read | fs::perms::owner_exec);
    const std::string err = in::write_atomic(locked / "api-key", "x", 0600);
    fs::permissions(locked, fs::perms::owner_all);
    EXPECT(err.contains("cannot create") && err.contains("Permission denied"));
#endif
}

}  // namespace

int main() {
    return tona::test::guard("owner_only", [&] {
        return run("owner_only", [&] {
            test_the_key_file_is_owner_only();
            test_the_plan_says_how_the_key_is_protected_and_writes_native_paths();
            test_no_key_step_without_a_key();
            test_a_write_in_a_read_only_folder_names_the_reason();
        });
    });
}
