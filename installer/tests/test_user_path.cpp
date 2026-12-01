// The string rules of the user PATH on Windows (core/user_path.h) and the plan step. The registry is not touched.
#include <string>

#include "core/user_path.h"
#include "tests/test_support.h"

namespace in = tona::install;
using namespace tona::test;

namespace {

const std::string kDir = "C:\\Users\\a\\AppData\\Local\\tona\\current\\bin";

void test_add_appends_once() {
    EXPECT(in::path_value_with("", kDir) == kDir);
    EXPECT(in::path_value_with("C:\\x;C:\\y", kDir) == "C:\\x;C:\\y;" + kDir);
    EXPECT(in::path_value_with("C:\\x;", kDir) == "C:\\x;" + kDir);  // no empty entry in between
    const std::string once = in::path_value_with("C:\\x", kDir);
    EXPECT(in::path_value_with(once, kDir) == once);  // no duplicate
}

void test_entries_compare_without_case_and_trailing_slash() {
    const std::string v = "C:\\x;c:\\USERS\\A\\appdata\\local\\TONA\\current\\bin\\;C:\\y";
    EXPECT(in::path_value_with(v, kDir) == v);
    EXPECT(in::path_value_with("C:/Users/a/AppData/Local/tona/current/bin", kDir) ==
           "C:/Users/a/AppData/Local/tona/current/bin");
    EXPECT(in::path_value_with("C:\\x;" + kDir + "2", kDir) ==
           "C:\\x;" + kDir + "2;" + kDir);  // a longer name is another
}

void test_remove_takes_every_matching_entry_only() {
    EXPECT(in::path_value_without("C:\\x;" + kDir + ";C:\\y", kDir) == "C:\\x;C:\\y");
    EXPECT(in::path_value_without(kDir + ";C:\\x;" + kDir + "\\", kDir) == "C:\\x");
    EXPECT(in::path_value_without(kDir, kDir).empty());
    const std::string untouched = "%SystemRoot%\\system32;;C:\\x;";
    EXPECT(in::path_value_without(untouched, kDir) == untouched);  // %variables and empty entries stay as they are
}

void test_the_step() {
    const in::Step todo = in::user_path_step("C:/a/tona/current/bin", "C:\\Windows;C:\\x");
    EXPECT(!todo.done && todo.title.contains("user PATH") && todo.action);
#ifdef _WIN32
    EXPECT(in::user_path_step("C:/a/tona/current/bin", "C:\\Windows;C:\\a\\tona\\current\\bin").done);
#else
    bool changed = true;
    EXPECT(!in::update_user_path(true, kDir, changed).empty() && !changed);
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
        });
    });
}
