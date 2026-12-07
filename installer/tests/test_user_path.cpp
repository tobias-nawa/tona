// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The string rules of the user PATH on Windows (core/win/user_path.h) and the plan step. The registry is not touched.
#include <string>
#include <vector>

#include "core/sys.h"
#include "core/win/user_path.h"
#include "testing/test_support.h"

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
    EXPECT(in::user_path_note().contains("tona uninstall"));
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
        });
    });
}
