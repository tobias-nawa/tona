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
    s.keys("enter space enter");  // Inkling off: its terms would ask for a licence page first
    s.wizard().wait_installed();
    SEE(s, "Stopped, see the log (l). After fixing it, run tona setup again.");
    s.keys("l");
    NOT_SEE(s, "…");
    NOT_SEE(s, "see the log");
    SEE(s, "n.minisig): server answered");  // the long address is wrapped at the edge, not cut
    SEE(s, "and nothing more");
}

// The advice under a stopped installation fits the step that failed
void test_stop_advice() {
    const std::string later = in::stop_advice(false, "");
    EXPECT(later.contains("run tona setup again"));
    const std::string hash = in::stop_advice(true, "Nothing installed: tona-server: hash does not match the manifest");
    EXPECT(hash.contains("Nothing was installed") && hash.contains("did not match") && hash.contains("report it"));
    EXPECT(hash.contains("https://github.com/tobias-nawa/tona/issues") && !hash.contains("tona setup"));
    EXPECT(in::stop_advice(true, "signature check failed: signature was made with an unknown key").contains("report"));
    const std::string net = in::stop_advice(true, "request failed: Could not establish connection");
    EXPECT(net.contains("Nothing was installed") && net.contains("Check the network") && !net.contains("report"));
    EXPECT(!net.contains("tona setup"));
    // A release that is not there or a developer build is no network problem: the step itself says what it is
    const std::string other = in::stop_advice(true, "manifest download failed: server answered HTTP 404");
    EXPECT(other.contains("Nothing was installed") && other.contains("step below") && !other.contains("network"));
}

void test_model_of_step_title() {
    EXPECT(in::model_of_step_title("Fetch and verify coder (SHA-256)") == "coder");
    EXPECT(in::model_of_step_title("Fetch and verify model coder (SHA-256)") == "coder");
    EXPECT(in::model_of_step_title("Fetch and verify drafter coder-mtp").empty());
    EXPECT(in::model_of_step_title("Command tona in ~/.local/bin").empty());
}

// A failed first step of a release install says nothing is installed; a later one keeps `tona setup`
void test_stop_text_on_page() {
    Session s(amd_pc());
    s.wizard().set_step_runner([](const in::Step& st, const std::string&, const in::LineFn& l) {
        if (st.title.starts_with("Command tona")) return 0;
        if (!st.title.starts_with("Download, verify and install") && !st.title.starts_with("Fetch the signed"))
            return 0;
        l("Nothing installed: tona-server: hash does not match the manifest");
        return 1;
    });
    s.keys("enter space enter");  // Inkling off: its terms would ask for a licence page first
    s.wizard().wait_installed();
    SEE(s, "Nothing was installed: the download did not match");
    NOT_SEE(s, "After fixing it");
}

}  // namespace

int main() {
    return run("tui_log", [] {
        test_log_view_text();
        test_stop_advice();
        test_model_of_step_title();
        test_stop_text_on_page();
    });
}
