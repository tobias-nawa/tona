// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for the folder rules of `tona uninstall`: the models folder against the install root, and the script that
// removes the files of a running Windows installation later.
#include <string>

#include "client/commands/manage_cmd.h"
#include "client/env.h"
#include "client/tests/client_testkit.h"
#include "core/config.h"

using namespace tona::client;
using namespace tona::test;

namespace {

void test_models_dir_conflict_and_env_fallback() {
    EXPECT(!tona::install::models_dir_conflict("/opt/tona", "/opt/tona").empty());
    EXPECT(!tona::install::models_dir_conflict("/opt/tona", "/opt").empty());
    EXPECT(!tona::install::models_dir_conflict("/opt/tona", "/opt/tona/app/models").empty());
    EXPECT(tona::install::models_dir_conflict("/opt/tona", "/opt/tona/models").empty());
    EXPECT(tona::install::models_dir_conflict("/opt/tona", "/srv/models").empty());
    EXPECT(tona::install::models_dir_conflict("", "/srv/models").empty());
    set_env("TONA_MODELS_DIR", "/opt/tona");
    const Env env = Env::for_release("/opt/tona");
    unset_env("TONA_MODELS_DIR");
    EXPECT(env.models_dir == "/opt/tona/models");
    EXPECT(has(env.config_error, "install folder"));
}

void test_build_win_remove_later_script() {
    const std::string ping = R"(C:\Windows\System32\ping.exe)";
    const std::string root = R"(C:\Users\Jane Doe\AppData\Local\tona)";
    const std::string versions = root + R"(\versions)";
    const std::string with_models = build_win_remove_later_script(ping, {versions}, root, true);
    EXPECT(
        with_models ==
        R"("C:\Windows\System32\ping.exe" -n 4 127.0.0.1 >NUL & rmdir /s /q "C:\Users\Jane Doe\AppData\Local\tona\versions" & rmdir "C:\Users\Jane Doe\AppData\Local\tona")");
    const std::string keep_models = build_win_remove_later_script(ping, {versions}, root, false);
    EXPECT(
        keep_models ==
        R"("C:\Windows\System32\ping.exe" -n 4 127.0.0.1 >NUL & rmdir /s /q "C:\Users\Jane Doe\AppData\Local\tona\versions")");
    // Fail closed when ping_exe or any path is empty or contains cmd metacharacters
    EXPECT(build_win_remove_later_script("", {versions}, root, false).empty());
    EXPECT(build_win_remove_later_script(R"(C:\bad&dir\ping.exe)", {versions}, root, false).empty());
    EXPECT(build_win_remove_later_script(ping, {R"(C:\bad"path)"}, root, false).empty());
    EXPECT(build_win_remove_later_script(ping, {versions}, R"(C:\bad%root)", true).empty());
}

}  // namespace

int main() {
    return run("manage_paths", [] {
        test_models_dir_conflict_and_env_fallback();
        test_build_win_remove_later_script();
    });
}
