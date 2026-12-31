// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Accepting the licenses of the chosen models creates the install root; it must be the owner's alone, or the release
// install that follows refuses it. Usage: test_tui_policy_root
#include <filesystem>
#include <string>

#include "core/policy/use_policy.h"
#include "tests/tui/tui_driver.h"
#include "update/tests/update_testkit.h"

using namespace tona::test;
using namespace tona::test::tui;

int main() {
    return run("tui_policy_root", [] {
        namespace fs = std::filesystem;
        const std::string body = "Use this model responsibly.";
        TestServer srv;
        srv.set("/policy", Route("<html><body><main><p>" + body + "</p></main></body></html>"));
        const std::string url = "http://127.0.0.1:" + std::to_string(srv.port()) + "/policy";
        const in::UsePolicy policy{"Model Acceptable Use Policy", url, in::policy_hash(body), "2026-11-30"};
        in::set_policy_source(
            [&](const in::CatalogEntry& e) { return e.id == "inkling-2-mini-iq3_s" ? policy : in::UsePolicy{}; });
        in::ModelSource src;
        src.base = "http://127.0.0.1:" + std::to_string(srv.port());
        src.fetch.allow_http_loopback = true;
        src.attempts = 1;
        Session s(amd_pc(), "tui-policy-root");
        s.wizard().set_policy_model_source(src);
        s.keys("down space enter enter");
        SEE(s, "Licenses");
        s.keys("y");
        s.wizard().wait_installed();
        const fs::perms open = fs::perms::group_all | fs::perms::others_all;
        EXPECT((fs::status(s.home() / "root").permissions() & open) == fs::perms::none);
        in::set_policy_source({});
        return 0;
    });
}
