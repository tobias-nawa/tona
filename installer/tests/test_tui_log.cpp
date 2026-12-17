// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The log view of the installation (`l`): long lines are wrapped, not cut, and it does not point at itself.
#include <string>
#include <string_view>

#include "tests/tui_driver.h"

using namespace tona::test;
using namespace tona::test::tui;

namespace {

constexpr std::string_view kLong =
    "signature download failed "
    "(https://github.com/tobias-nawa/tona/releases/download/v1.0.0-rc.3/manifest.json.minisig): "
    "server answered HTTP 404 for the address above and nothing more";

void test_log_view_text() {
    Session s(amd_pc());
    s.wizard().set_step_runner([](const in::Step& st, const std::string&, const in::LineFn& l) {
        if (st.title != "Settings for the command tona") return 0;  // a step of every platform (release_steps.cpp)
        l(std::string(kLong));
        return 1;
    });
    s.keys("enter enter");
    s.wizard().wait_installed();
    SEE(s, "Stopped, see the log (l)");
    s.keys("l");
    NOT_SEE(s, "…");
    NOT_SEE(s, "see the log");
    SEE(s, "n.minisig): server answered");  // the long address is wrapped at the edge, not cut
    SEE(s, "and nothing more");
}

}  // namespace

int main() {
    return run("tui_log", [] { test_log_view_text(); });
}
