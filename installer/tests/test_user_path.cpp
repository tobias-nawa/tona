// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The string rules of the user PATH on Windows (core/win/user_path.h) and the plan step. The registry is not touched.
#include <filesystem>
#include <string>
#include <vector>

#include "core/release/release_steps.h"
#include "core/sys.h"
#include "core/win/user_path.h"
#include "testing/test_support.h"

namespace fs = std::filesystem;
namespace in = tona::install;
using namespace tona::test;

namespace {

std::string dir() { return R"(C:\Users\a\AppData\Local\tona\current\bin)"; }

void test_add_appends_once() {
    EXPECT(in::path_value_with("", dir()) == dir());
    EXPECT(in::path_value_with(R"(C:\x;C:\y)", dir()) == R"(C:\x;C:\y;)" + dir());
    EXPECT(in::path_value_with(R"(C:\x;)", dir()) == R"(C:\x;)" + dir());  // no empty entry in between
    const std::string once = in::path_value_with(R"(C:\x)", dir());
    EXPECT(in::path_value_with(once, dir()) == once);  // no duplicate
}

void test_entries_compare_without_case_and_trailing_slash() {
    const std::string v = R"(C:\x;c:\USERS\A\appdata\local\TONA\current\bin\;C:\y)";
    EXPECT(in::path_value_with(v, dir()) == v);
    const std::string slashes = "C:/Users/a/AppData/Local/tona/current/bin";
    EXPECT(in::path_value_with(slashes, dir()) == slashes);
    EXPECT(in::path_value_with(R"(C:\x;)" + dir() + "2", dir()) == R"(C:\x;)" + dir() + "2;" + dir());  // another name
}

void test_remove_takes_every_matching_entry_only() {
    EXPECT(in::path_value_without(R"(C:\x;)" + dir() + R"(;C:\y)", dir()) == R"(C:\x;C:\y)");
    EXPECT(in::path_value_without(dir() + R"(;C:\x;)" + dir() + "\\", dir()) == R"(C:\x)");
    EXPECT(in::path_value_without(dir(), dir()).empty());
    const std::string untouched = R"(%SystemRoot%\system32;;C:\x;)";
    EXPECT(in::path_value_without(untouched, dir()) == untouched);  // %variables and empty entries stay as they are
}

void test_the_step() {
    const in::Step todo = in::user_path_step("C:/a/tona/current/bin", R"(C:\Windows;C:\x)");
    EXPECT(!todo.done && todo.title.contains("user PATH") && todo.action);
#ifdef _WIN32
    EXPECT(in::user_path_step("C:/a/tona/current/bin", R"(C:\Windows;C:\a\tona\current\bin)").done);
#else
    bool changed = true;
    EXPECT(!in::update_user_path(true, dir(), changed).empty() && !changed);
#endif
}

void test_the_labels_name_the_folder_and_the_user_path() {
    const std::string label = in::user_path_label("C:/a/tona/current/bin");
    EXPECT(label.starts_with("Add ") && label.contains("tona") && label.ends_with("to your user PATH"));
    EXPECT(!label.contains("zshrc") && !label.contains('~'));
    EXPECT(in::user_path_note() == "changes the value Path of your user account");
    EXPECT(in::user_path_advice("C:/a/bin", "/x", true) ==
           std::vector<std::string>{"✓ added to your user PATH, open a new terminal"});
    const auto hint = in::user_path_advice("C:/a/bin", "/x", false);
    EXPECT(hint.size() == 2 && hint[0].contains("is not in your PATH") && hint[1].contains("Environment Variables"));
}

// The seam of the tests: the user PATH is a file, the registry stays untouched
void test_the_file_seam() {
    TempDir tmp("user-path-seam");
    const std::string file = (tmp.path() / "path.txt").string();
    set_env("TONA_USER_PATH_FILE", file.c_str());
    bool changed = false;
    EXPECT(in::update_user_path(true, dir(), changed).empty() && changed);
    EXPECT(in::read_file(file) == dir() + "\n");
    EXPECT(in::update_user_path(true, dir(), changed).empty() && !changed);  // already there
    EXPECT(in::update_user_path(false, dir(), changed).empty() && changed);
    EXPECT(in::read_file(file) == "\n");
    EXPECT(in::update_user_path(false, dir(), changed).empty() && !changed);
    unset_env("TONA_USER_PATH_FILE");
}

void test_plan_user_path_reg_types() {
    // Missing PATH (ERROR_FILE_NOT_FOUND): writes REG_SZ for plain paths, REG_EXPAND_SZ when `%` is present
    const in::PathReadStatus missing{.ok = true, .missing = true, .type = in::PathRegType::None};
    const in::PathUpdatePlan plain = in::plan_user_path_update(missing, true, dir());
    EXPECT(plain.ok);
    EXPECT(plain.changed);
    EXPECT(plain.next == dir());
    EXPECT(plain.write_type == in::PathRegType::Sz);

    const std::string expanded_dir = R"(%LOCALAPPDATA%\tona\current\bin)";
    const in::PathUpdatePlan exp = in::plan_user_path_update(missing, true, expanded_dir);
    EXPECT(exp.ok);
    EXPECT(exp.changed);
    EXPECT(exp.next == expanded_dir);
    EXPECT(exp.write_type == in::PathRegType::ExpandSz);

    // Existing REG_SZ stays REG_SZ unless `%` is introduced; existing REG_EXPAND_SZ is always preserved
    const in::PathReadStatus existing_sz{.ok = true, .type = in::PathRegType::Sz, .value = R"(C:\Tools)"};
    const in::PathUpdatePlan add_sz = in::plan_user_path_update(existing_sz, true, dir());
    EXPECT(add_sz.ok);
    EXPECT(add_sz.changed);
    EXPECT(add_sz.write_type == in::PathRegType::Sz);
    EXPECT(add_sz.next == R"(C:\Tools;)" + dir());

    const in::PathUpdatePlan upgrade = in::plan_user_path_update(existing_sz, true, expanded_dir);
    EXPECT(upgrade.ok);
    EXPECT(upgrade.changed);
    EXPECT(upgrade.write_type == in::PathRegType::ExpandSz);

    const in::PathReadStatus existing_exp{.ok = true, .type = in::PathRegType::ExpandSz, .value = R"(C:\Tools)"};
    const in::PathUpdatePlan keep_exp = in::plan_user_path_update(existing_exp, true, dir());
    EXPECT(keep_exp.ok);
    EXPECT(keep_exp.changed);
    EXPECT(keep_exp.write_type == in::PathRegType::ExpandSz);
}

void test_plan_user_path_aborts_on_error() {
    // Already present / absent on remove: no write needed
    const in::PathReadStatus present{.ok = true, .type = in::PathRegType::Sz, .value = dir()};
    const in::PathUpdatePlan noop_add = in::plan_user_path_update(present, true, dir());
    EXPECT(noop_add.ok);
    EXPECT(!noop_add.changed);

    const in::PathReadStatus missing{.ok = true, .missing = true, .type = in::PathRegType::None};
    const in::PathUpdatePlan noop_rm = in::plan_user_path_update(missing, false, dir());
    EXPECT(noop_rm.ok);
    EXPECT(!noop_rm.changed);

    // Any registry read error aborts without authorizing a write (never wipes existing PATH)
    const in::PathReadStatus read_err{.ok = false, .error = "cannot read the user PATH (error 5)"};
    const in::PathUpdatePlan aborted = in::plan_user_path_update(read_err, true, dir());
    EXPECT(!aborted.ok);
    EXPECT(!aborted.changed);
    EXPECT(aborted.error.contains("error 5"));

    // Unexpected registry type (e.g. REG_DWORD / REG_MULTI_SZ) aborts without writing
    const in::PathReadStatus bad_type{.ok = true, .missing = false, .type = in::PathRegType::Other, .value = "x"};
    const in::PathUpdatePlan refused = in::plan_user_path_update(bad_type, true, dir());
    EXPECT(!refused.ok);
    EXPECT(!refused.changed);
    EXPECT(refused.error.contains("unexpected registry type"));

    const in::PathReadStatus none_present{.ok = true, .missing = false, .type = in::PathRegType::None};
    const in::PathUpdatePlan refused_none = in::plan_user_path_update(none_present, false, dir());
    EXPECT(!refused_none.ok);
    EXPECT(!refused_none.changed);
}

void test_plan_user_path_rejects_relative_paths() {
    const in::PathReadStatus existing{.ok = true, .type = in::PathRegType::Sz, .value = R"(C:\Tools)"};
    for (const char* bad : {"", ".", R"(tona\current\bin)", "./tona/current/bin", R"(C:tona\bin)", R"(\tona\bin)",
                            R"(%UNCLOSED\bin)", R"(%%\bin)", R"(\\)"}) {
        const in::PathUpdatePlan plan = in::plan_user_path_update(existing, true, bad);
        EXPECT(!plan.ok);
        EXPECT(!plan.changed);
        EXPECT(plan.error.contains("absolute path"));
    }
    // UNC, drive-qualified, and %VAR%-rooted paths are accepted
    for (const char* good : {R"(C:\tona\current\bin)", "C:/tona/current/bin", R"(\\fileserver\share\tona\bin)",
                             R"(%LOCALAPPDATA%\tona\current\bin)"}) {
        const in::PathUpdatePlan plan = in::plan_user_path_update(existing, true, good);
        EXPECT(plan.ok);
        EXPECT(plan.changed);
    }
    // The file seam also refuses relative paths on add without touching the file
    TempDir tmp("user-path-relative");
    const std::string file = (tmp.path() / "path.txt").string();
    set_env("TONA_USER_PATH_FILE", file.c_str());
    bool changed = true;
    EXPECT(!in::update_user_path(true, R"(relative\current\bin)", changed).empty() && !changed);
    EXPECT(!fs::exists(file));
    unset_env("TONA_USER_PATH_FILE");
}

void test_release_target_absolutizes_relative_root() {
    const in::Target t = in::release_target("relative-tona/sub/");
    EXPECT(fs::path(t.root).is_absolute());
    EXPECT(!t.root.ends_with('/') && !t.root.ends_with('\\'));
    EXPECT(fs::path(t.models_dir).is_absolute() && t.models_dir == t.root + "/models");
    EXPECT(fs::path(t.cache_dir).is_absolute() && t.cache_dir == t.root + "/prompt-cache");
    EXPECT(fs::path(t.bin_dir).is_absolute());
#ifdef _WIN32
    EXPECT(t.bin_dir == t.root + "/current/bin");
#endif
}

}  // namespace

int main() {
    return tona::test::guard("user_path", [&] {
        return run("user_path", [&] {
            test_add_appends_once();
            test_entries_compare_without_case_and_trailing_slash();
            test_remove_takes_every_matching_entry_only();
            test_the_step();
            test_the_labels_name_the_folder_and_the_user_path();
            test_the_file_seam();
            test_plan_user_path_reg_types();
            test_plan_user_path_aborts_on_error();
            test_plan_user_path_rejects_relative_paths();
            test_release_target_absolutizes_relative_root();
        });
    });
}
